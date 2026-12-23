"""零真值实时 RGB-D 感知：机械臂自遮挡剔除、黄色木板任意物体分割、右边竹篮与提手 3D 障碍分析。

木板上的物体这样找（不需要任何类别先验）：
1. 全部换到木板坐标系（z=0 是木板上表面），每台相机再用自己实测的板面校准高度（深度有 1~3mm 的整体漂移，不校准时薄物体整个低于门槛）；
2. SAM 在木板范围内撒点，把所有东西的轮廓都分出来（薄支架、扁平壳这类深度看不清的部分也能分出来）；
3. 有高度的轮廓才算可抓物体；太薄或没有可靠深度（透明、反光）的只报告、不去抓；
4. SAM 没覆盖到、但深度明显高出板面的点，按 3D 连通性补成物体。
"""

from __future__ import annotations

import dataclasses
import functools
import gc
from typing import Any

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .cameras import CameraView
from .collision import CollisionChecker
from .config import BenchConfig, apply
from .segment import (
    BoardFit,
    SeenSpace,
    SensingError,
    board_visibility,
    clean_height,
    contrast,
    distance_to_outline,
    drop_flat_noise,
    fit_board_plane,
    group_parts,
    grow_to_full_height,
    hidden_continuation,
    in_board,
    register_to_board,
    sam_board_masks,
    sharpen_surface,
)


@dataclasses.dataclass
class DetectedObject:
    """木板区域内检测到的一个待抓物体。几何量存在木板坐标系里（z = 高出板面多少），*_left 是换算到 left_base 的。"""

    object_id: int
    label: str
    score: float
    points: np.ndarray             # (N, 3) 融合点云
    mask_high: np.ndarray          # (H, W) bool，cam_high 下的 2D 掩码
    bbox_high: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    T_left_board: np.ndarray
    graspable: bool = True
    reason: str = ""               # 不可抓时的原因（太薄、没有可靠深度）
    surface: np.ndarray | None = None  # (K, 3) 还原边缘模糊后的表面，抓取生成用；None 时用 points
    hidden: np.ndarray | None = None   # (M, 3) 被手臂挡住、假设物体还在延伸的部分：不能夹、也不能碰

    @functools.cached_property
    def low(self) -> np.ndarray:
        return np.percentile(self.points, 2, axis=0)

    @functools.cached_property
    def high(self) -> np.ndarray:
        return np.percentile(self.points, 98, axis=0)

    @property
    def height_m(self) -> float:
        return float(self.high[2])

    @functools.cached_property
    def points_left(self) -> np.ndarray:
        return apply(self.T_left_board, self.points)

    @functools.cached_property
    def centroid_left(self) -> np.ndarray:
        return np.median(self.points_left, axis=0)

    @functools.cached_property
    def bbox_min_left(self) -> np.ndarray:
        return np.percentile(self.points_left, 2, axis=0)

    @functools.cached_property
    def bbox_max_left(self) -> np.ndarray:
        return np.percentile(self.points_left, 98, axis=0)

    @property
    def radius_xy_m(self) -> float:
        span = self.high[:2] - self.low[:2]
        return float(0.5 * np.hypot(span[0], span[1]))


@dataclasses.dataclass
class BasketAnalysis:
    """右边竹篮及拱形提手的实测 3D 几何与最优投放点。"""

    basket_points_left: np.ndarray
    handle_points_left: np.ndarray
    rim_z_m: float
    handle_max_z_m: float
    drop_xy_m: np.ndarray          # (2,) 推荐投放点 XY
    drop_z_m: float                # 推荐投放时 TCP 高度
    transit_z_m: float             # 飞越篮子提手的巡航高度
    candidate_scores: list[dict[str, Any]]


@dataclasses.dataclass
class ScenePerception:
    """单帧全场景感知结果。"""

    objects: list[DetectedObject]
    selected: DetectedObject | None
    basket: BasketAnalysis
    scene_points_left: np.ndarray  # 剔除机械臂自身后的工作台场景点云
    obstacle_points_left: np.ndarray  # 剔除机械臂自身 + 选中目标后的障碍点云（含篮子提手、咖啡机、其余物体）
    robot_mask_high: np.ndarray    # (H, W) bool，cam_high 中机械臂自身投影掩码
    skipped: list[DetectedObject] = dataclasses.field(default_factory=list)  # 看得到但不能抓的（太薄/没有深度）
    board_fits: dict[str, BoardFit] = dataclasses.field(default_factory=dict)
    space: SeenSpace | None = None  # 哪些空间被相机确认是空的（抓取打分用，木板坐标系）

    @property
    def graspable_objects(self) -> list[DetectedObject]:
        return [o for o in self.objects if o.graspable]


def _cluster_3d_points(pts: np.ndarray, radius_m: float = 0.018, min_points: int = 80) -> list[np.ndarray]:
    """纯 SciPy cKDTree 3D 欧氏连通聚类（零 sklearn 依赖）。"""
    n = len(pts)
    if n < min_points:
        return []
    # 先做 4mm 体素降采样加速图聚类，再映射回原始点
    vox = np.floor(pts / 0.004).astype(np.int32)
    _, uniq_idx, inv = np.unique(vox, axis=0, return_index=True, return_inverse=True)
    vpts = pts[uniq_idx]
    tree = cKDTree(vpts)
    adj = tree.query_ball_tree(tree, r=radius_m)

    m = len(vpts)
    visited = np.zeros(m, dtype=bool)
    clusters: list[np.ndarray] = []
    for i in range(m):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for nb in adj[u]:
                if not visited[nb]:
                    visited[nb] = True
                    stack.append(nb)
        comp_mask = np.isin(inv, comp)
        idx = np.nonzero(comp_mask)[0]
        if len(idx) >= min_points:
            clusters.append(idx)
    clusters.sort(key=len, reverse=True)
    return clusters


def _detect_prompt_owlv2(rgb: np.ndarray, prompt: str, roi_bbox: tuple[int, int, int, int]) -> list[tuple[tuple[int, int, int, int], float]]:
    """可选语言引导检测：用本地缓存的 OWLv2 在木板 ROI 内定位指定物体。"""
    import torch
    from PIL import Image
    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble", local_files_only=True)
    model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble", local_files_only=True).to(device).eval()

    x1, y1, x2, y2 = roi_bbox
    crop = rgb[y1:y2, x1:x2]
    pil = Image.fromarray(crop)
    texts = [[prompt]]
    inputs = processor(text=texts, images=pil, return_tensors="pt").to(device)
    with torch.inference_mode():
        outputs = model(**inputs)
    target_sizes = torch.tensor([pil.size[::-1]], device=device)
    res = processor.post_process_grounded_object_detection(outputs, target_sizes=target_sizes, threshold=0.12)[0]

    hits: list[tuple[tuple[int, int, int, int], float]] = []
    for box, score in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy()):
        bx1, by1, bx2, by2 = [int(round(v)) for v in box]
        hits.append(((x1 + bx1, y1 + by1, x1 + bx2, y1 + by2), float(score)))
    hits.sort(key=lambda t: -t[1])

    del model, processor, inputs, outputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return hits


def analyze_basket(cfg: BenchConfig, scene_pts_left: np.ndarray) -> BasketAnalysis:
    """从实时 RGB-D 点云中分析右边竹篮的篮沿高度、拱形提手最高点与最空旷投放点。"""
    bcfg = cfg.basket
    rx0, rx1 = bcfg["roi_x_range_m"]
    ry0, ry1 = bcfg["roi_y_range_m"]
    in_roi = (
        (scene_pts_left[:, 0] >= rx0)
        & (scene_pts_left[:, 0] <= rx1)
        & (scene_pts_left[:, 1] >= ry0)
        & (scene_pts_left[:, 1] <= ry1)
        & (scene_pts_left[:, 2] >= -0.025)
        & (scene_pts_left[:, 2] <= 0.40)
    )
    b_pts = scene_pts_left[in_roi]

    if len(b_pts) < 100 or float(np.percentile(b_pts[:, 2], 99.0)) < 0.07:
        rim_z = float(bcfg["rim_z_fallback_m"])
        handle_z = float(bcfg["handle_z_fallback_m"])
        handle_pts = np.zeros((0, 3), dtype=np.float64)
    else:
        # 提手是篮子上方最高的一段拱形结构（显著高于篮沿）
        z_vals = b_pts[:, 2]
        handle_z = float(np.percentile(z_vals, 99.5))
        # 篮沿大约在 0.06~0.18m 区间（显著低于拱形提手）
        rim_candidates = z_vals[(z_vals >= 0.06) & (z_vals <= min(0.18, handle_z - 0.03))]
        rim_z = float(np.percentile(rim_candidates, 90)) if len(rim_candidates) > 50 else float(bcfg["rim_z_fallback_m"])
        handle_pts = b_pts[b_pts[:, 2] >= rim_z + 0.035]

    # 对候选投放 XY 评分：选在篮子内部、且 2D 上离拱形提手最远、离左臂最舒适的点！
    handle_xy_tree = cKDTree(handle_pts[:, :2]) if len(handle_pts) >= 20 else None
    center_xy = np.asarray(bcfg["center_xy_m"], dtype=np.float64)
    radius = float(bcfg["radius_m"])
    other_arm_y = float(cfg.safety.get("other_arm_y_limit_m", -0.42))

    scored: list[dict[str, Any]] = []
    for xy in bcfg["drop_candidates_xy_m"]:
        p = np.asarray(xy, dtype=np.float64)
        # 距篮心的距离（越小越稳，不易砸在篮沿上）
        d_center = float(np.linalg.norm(p - center_xy))
        if d_center > radius - 0.035:
            continue
        if p[1] < other_arm_y + 0.05:
            continue
        # 距提手 2D 投影的最小距离（越大说明该象限上方没有提手遮挡！）
        d_handle = float(handle_xy_tree.query(p)[0]) if handle_xy_tree is not None else 0.12
        # 该点上方 6cm 圆柱内实测点云最高 Z
        if len(b_pts) > 0:
            col = np.linalg.norm(b_pts[:, :2] - p[None, :], axis=1) < 0.055
            col_max_z = float(np.percentile(b_pts[col, 2], 98)) if col.sum() >= 10 else rim_z
        else:
            col_max_z = rim_z
        # 综合打分：优先上方无提手（col_max_z 低且 d_handle 大），其次靠近篮心
        score = 2.0 * min(d_handle, 0.12) - 1.5 * max(0.0, col_max_z - rim_z) - 0.6 * d_center
        scored.append(
            {
                "xy": [float(p[0]), float(p[1])],
                "d_center_m": round(d_center, 4),
                "d_handle_xy_m": round(d_handle, 4),
                "local_max_z_m": round(col_max_z, 4),
                "score": round(score, 4),
            }
        )

    if not scored:
        best_xy = center_xy.copy()
        local_z = handle_z
    else:
        scored.sort(key=lambda d: -d["score"])
        best_xy = np.asarray(scored[0]["xy"], dtype=np.float64)
        local_z = float(scored[0]["local_max_z_m"])

    # 投放高度：如果选中的象限完全避开了提手（d_handle >= 5.5cm 且 local_max_z 接近篮沿），
    # 仍保证至少在篮沿上方 +4cm（避免夹爪碰到篮沿），若在提手附近则直接在提手上方安全释放！
    transit_z = float(np.clip(handle_z + float(bcfg["transit_clearance_above_handle_m"]), 0.28, 0.36))
    if scored and scored[0]["d_handle_xy_m"] >= 0.055 and local_z < handle_z - 0.04:
        drop_z = float(np.clip(max(rim_z + 0.055, local_z + 0.050), float(bcfg["min_drop_z_m"]), float(bcfg["max_drop_z_m"])))
    else:
        drop_z = float(np.clip(handle_z + float(bcfg["drop_clearance_above_handle_m"]), float(bcfg["min_drop_z_m"]), float(bcfg["max_drop_z_m"])))

    return BasketAnalysis(
        basket_points_left=b_pts,
        handle_points_left=handle_pts,
        rim_z_m=rim_z,
        handle_max_z_m=handle_z,
        drop_xy_m=best_xy,
        drop_z_m=drop_z,
        transit_z_m=transit_z,
        candidate_scores=scored,
    )


# ---- 以下到 _obstacle_points 为止，点和相机位姿都在木板坐标系里 ----
def _robot_mask(view: CameraView, arm_cloud: np.ndarray, near_arm_uv: np.ndarray) -> np.ndarray:
    """cam_high 里手臂挡住的像素：深度上贴着手臂的点 + 手臂模型的投影（手臂上没有深度的地方也算）。"""
    H, W = view.depth_m.shape
    m = np.zeros((H, W), dtype=np.uint8)
    uv = np.round(view.project(arm_cloud)).astype(np.int32)
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
    m[uv[ok, 1], uv[ok, 0]] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    if len(near_arm_uv):
        m[near_arm_uv[:, 1], near_arm_uv[:, 0]] = 1
    return cv2.dilate(m, np.ones((7, 7), np.uint8)) > 0


def _height_map(view: CameraView, fit: BoardFit) -> np.ndarray:
    """(H, W) 每个像素高出实测板面的高度（米），做过 5x5 中值平滑；没有深度处为 NaN。"""
    out = np.full(view.depth_m.shape, np.nan, dtype=np.float32)
    pts, uv = view.unproject(z_min=0.14, z_max=1.50, in_left_base=True)
    if len(pts):
        out[uv[:, 1], uv[:, 0]] = fit.height(pts)
    known = np.isfinite(out)
    smooth = cv2.medianBlur(np.where(known, out, 0.0).astype(np.float32), 5)
    return np.where(known, smooth, np.nan)


def _drop_isolated(pts: np.ndarray, radius_m: float, min_neighbours: int) -> np.ndarray:
    """去掉孤零零飘在空中的深度噪点（真实表面的点周围总有很多邻居）。"""
    if len(pts) < min_neighbours:
        return pts[:0]
    n = cKDTree(pts).query_ball_point(pts, r=radius_m, return_length=True)
    return pts[n >= min_neighbours]


def _make_object(cfg: BenchConfig, pts: np.ndarray, mask: np.ndarray, valid_ratio: float = 1.0) -> DetectedObject:
    ys, xs = np.nonzero(mask)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else (0, 0, 0, 0)
    obj = DetectedObject(0, "", float(min(1.0, len(pts) / 1500.0)), pts, mask, bbox, cfg.T_left_board)
    if valid_ratio < 0.35:
        obj.graspable, obj.reason = False, "没有可靠深度（透明、反光或纯黑）"
    elif obj.height_m < float(cfg.board.get("min_graspable_height_m", 0.0035)):
        obj.graspable, obj.reason = False, f"太薄（约 {obj.height_m * 1000:.0f}mm），或透明导致测不到高度"
    return obj


def _find_objects(
    cfg: BenchConfig,
    v_high: CameraView,
    height: np.ndarray,
    pts_h: np.ndarray,
    uv_h: np.ndarray,
    pts_l: np.ndarray,
    blocked: np.ndarray,
    use_sam: bool,
    fit_h: BoardFit,
    v_low: CameraView | None = None,
    fit_l: BoardFit | None = None,
) -> list[DetectedObject]:
    """SAM 轮廓 + 校准后的高度，找出木板上的全部物体。点云都已校准到标定板面。"""
    H, W = height.shape
    z_max = float(cfg.board["z_max_m"])
    groups: list[np.ndarray] = []
    if use_sam:
        try:
            masks = drop_flat_noise(v_high, cfg, sam_board_masks(v_high, cfg, blocked), height, blocked)
            groups = grow_to_full_height(group_parts(masks, height), height, blocked)
        except Exception as exc:   # SAM 加载失败（显存不足等）时只用深度，结果会漏掉很薄的部分
            print(f"[感知] SAM 分割不可用，仅用深度找物体：{exc}", flush=True)

    # 每个像素归属哪个轮廓（小轮廓优先，避免被大轮廓吞掉）
    owner = np.full((H, W), -1, dtype=np.int32)
    for k, m in enumerate(groups):
        owner[m & ~blocked] = k
    own_h = owner[uv_h[:, 1], uv_h[:, 0]] if len(uv_h) else np.zeros(0, dtype=np.int32)
    # cam_low 看到的侧面：投影进 cam_high 的轮廓，且确实高出板面
    own_l = np.full(len(pts_l), -1, dtype=np.int32)
    if len(pts_l) and groups:
        q = np.round(v_high.project(pts_l)).astype(np.int32)
        ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H) & (pts_l[:, 2] > 0.005) & in_board(pts_l, cfg, 0.01)
        own_l[ok] = owner[q[ok, 1], q[ok, 0]]

    # 紧贴手臂的像素会被手臂的深度"拖高"：以离手臂 10 像素以外的高度为准，明显更高的不要
    near_arm = cv2.dilate(blocked.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
    clean_top = []
    for m in groups:
        h = height[m & ~near_arm]
        h = h[np.isfinite(h)]
        clean_top.append(float(np.percentile(h, 98)) if len(h) >= 40 else np.inf)

    objects: list[DetectedObject] = []
    claimed_h = np.zeros(len(pts_h), dtype=bool)
    for k, m in enumerate(groups):
        mine = own_h == k
        bad = near_arm[uv_h[:, 1], uv_h[:, 0]] & (pts_h[:, 2] > 1.3 * clean_top[k])
        claimed_h |= mine & bad
        mine &= ~bad
        p = pts_h[mine]
        seen = int((m & ~blocked).sum())
        if seen < 50:
            continue
        inside = in_board(p, cfg, 0.015) & (p[:, 2] < z_max)
        p = p[inside]
        claimed_h |= mine
        ratio = len(p) / seen
        side = pts_l[own_l == k]
        if len(p) < 30:
            if ratio < 0.35 and len(side) < 30:
                # 看得到轮廓却没有深度：用轮廓在板面上的投影占位，只报告不抓
                vv, uu = np.nonzero(m)
                rays = np.column_stack([(uu - v_high.cx) / v_high.fx, (vv - v_high.cy) / v_high.fy, np.ones(len(uu))]) @ v_high.T_left_cam[:3, :3].T
                org = v_high.T_left_cam[:3, 3]
                p = org - rays * (org[2] / rays[:, 2])[:, None]
                if in_board(p, cfg).mean() > 0.7:
                    objects.append(_make_object(cfg, p, m, valid_ratio=ratio))
            continue
        # 轮廓高度取平滑后的 90 分位：薄物体单点噪声和厚度差不多大
        top = np.nanpercentile(height[m & ~blocked], 90)
        p = p.copy()
        p[:, 2] = np.clip(p[:, 2], 0.001, None)
        if top < 0.008:
            p[:, 2] = np.minimum(p[:, 2], max(float(top), 0.001))
        else:
            p = _drop_isolated(np.vstack([p, side]), 0.008, 4)
        if len(p) < 30:
            continue
        obj = _make_object(cfg, p, m, valid_ratio=ratio)
        free = m & ~blocked & ~(near_arm & (height > 1.3 * clean_top[k]))
        obj.surface = sharpen_surface(v_high, fit_h, height, free, holes=blocked)
        obj.hidden = hidden_continuation(v_high, fit_h, height, free, blocked | (m & ~free), v_low, fit_l)
        objects.append(obj)

    # 没有高度的轮廓必须和周围木板颜色明显不同，否则只是木纹
    silhouettes = np.logical_or.reduce(groups) if groups else np.zeros((H, W), dtype=bool)
    objects = [o for o in objects if o.graspable and o.height_m > 0.008 or contrast(v_high, o.mask_high, blocked | silhouettes) > 4.0]

    # SAM 没覆盖到、但深度明显高出板面的东西。物体轮廓外 25 像素（约 29mm）内的高点是 D435 的边缘拖影，
    # 不算新物体（但仍留在避障点云里）；贴着画面边缘的深度也不可靠。
    away = distance_to_outline(silhouettes)
    away[:, :10] = away[:, -10:] = 0.0
    away[:10] = away[-10:] = 0.0
    rest = [pts_h[(~claimed_h) & (away[uv_h[:, 1], uv_h[:, 0]] > 25)]]
    if len(pts_l):
        q = np.round(v_high.project(pts_l)).astype(np.int32)
        ok = (q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)
        ok[ok] = away[q[ok, 1], q[ok, 0]] > 25
        rest.append(pts_l[ok])
    rest = np.vstack(rest)
    rest = rest[in_board(rest, cfg) & (rest[:, 2] > float(cfg.board["z_min_above_board_m"])) & (rest[:, 2] < z_max)]
    for idx in _cluster_3d_points(rest, radius_m=float(cfg.board["cluster_radius_m"]), min_points=int(cfg.board["min_cluster_points"])):
        p = rest[idx]
        lo, hi = np.percentile(p[:, 2], [2, 98])
        if lo > 0.045 and hi - lo < 0.018:   # 悬空的深度碎片
            continue
        uv = np.round(v_high.project(p)).astype(np.int32)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        m = np.zeros((H, W), dtype=np.uint8)
        m[uv[ok, 1], uv[ok, 0]] = 1
        m = cv2.dilate(cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), np.ones((3, 3), np.uint8)) > 0
        m &= ~blocked
        if m.sum() < 40:
            continue
        objects.append(_make_object(cfg, p, m))

    objects.sort(key=lambda o: (not o.graspable, -len(o.points)))
    for i, o in enumerate(objects, start=1):
        o.object_id, o.label = i, f"board_object_{i}"
    return objects


def _obstacle_points(cfg: BenchConfig, scene_pts_left: np.ndarray, objects: list[DetectedObject], selected: DetectedObject | None) -> np.ndarray:
    """避障点云（left_base）：全场景减去要抓的目标、板面和桌面本身；木板上的其他物体始终保留。"""
    pts = apply(cfg.T_board_left, scene_pts_left)
    keep = pts[:, 2] > 0.012 - float(cfg.safety["table_below_board_m"])
    keep &= ~(in_board(pts, cfg, 0.02) & (pts[:, 2] <= 0.007))
    if selected is not None:
        pad = np.array([0.026, 0.026, 0.018])
        target = np.all((pts >= selected.low - pad) & (pts <= selected.high + pad), axis=1)
        others = [o.points for o in objects if o is not selected]
        if others and target.any():
            idx = np.flatnonzero(target)
            d_other = cKDTree(np.vstack(others)).query(pts[idx])[0]
            d_self = cKDTree(selected.points).query(pts[idx])[0]
            target[idx[(d_other < 0.006) & (d_other < d_self)]] = False
        keep &= ~target
    obs = scene_pts_left[keep]
    if len(obs):
        _, first = np.unique(np.floor(obs / 0.006).astype(np.int32), axis=0, return_index=True)
        obs = _drop_isolated(obs[first], 0.015, 4)
    return obs


def retarget(cfg: BenchConfig, scene: ScenePerception, obj: DetectedObject) -> ScenePerception:
    """换一个目标物体：只重算避障点云，不重新拍照。"""
    return dataclasses.replace(
        scene, selected=obj, obstacle_points_left=_obstacle_points(cfg, scene.scene_points_left, scene.objects + scene.skipped, obj)
    )


def perceive_scene(
    cfg: BenchConfig,
    views: dict[str, CameraView],
    checker: CollisionChecker,
    q_cur: np.ndarray,
    opening_m: float,
    *,
    prompt: str = "",
    use_sam: bool = True,
) -> ScenePerception:
    """融合 cam_high + cam_low 实时 RGB-D，检测黄色木板上全部物体并分析右边竹篮。

    画面不可靠时抛 SensingError（手臂挡住木板、深度缺失、篮子上方有人手），由调用方重拍或提示。
    """
    # 相机位姿换到木板坐标系：下面所有点的 z 就是离木板上表面的高度
    views = {n: dataclasses.replace(v, T_left_cam=cfg.T_board_left @ v.T_left_cam) for n, v in views.items()}
    v_high = views["cam_high"]
    v_low = views.get("cam_low")

    # 1. 剔除机械臂自身点云
    arm_cloud = apply(cfg.T_board_left, checker.all_arm_cloud(q_cur, opening_m))
    arm_tree, arm_margin = cKDTree(arm_cloud), 0.040
    pts_h, uv_h = v_high.unproject(z_min=0.14, z_max=1.50, in_left_base=True)
    keep_h = arm_tree.query(pts_h)[0] > arm_margin if len(pts_h) else np.zeros((0,), dtype=bool)
    blocked = _robot_mask(v_high, arm_cloud, uv_h[~keep_h])

    # 2. 画面是否可信
    free, depth_ok = board_visibility(v_high, cfg, blocked)
    if free < 0.55:
        raise SensingError(f"左臂挡住了木板（只看得到 {free * 100:.0f}%）。请先点「回停靠位」再规划。")
    if depth_ok < 0.60:
        raise SensingError(f"cam_high 板面深度只有 {depth_ok * 100:.0f}% 有效（相机刚启动，或被遮挡、反光），需要重拍。")
    pts_h, uv_h = pts_h[keep_h], uv_h[keep_h]
    fit_h = fit_board_plane(pts_h, cfg)
    if fit_h is None:
        raise SensingError("cam_high 量到的木板平面和标定对不上（板上东西太多，或相机、木板被动过）。重拍还是这样就要重新标定。")
    fits = {"cam_high": fit_h}

    # 3. 每台相机各自按实测板面校准高度，再融合
    height = _height_map(v_high, fit_h)
    pts_h = register_to_board(pts_h, fit_h, cfg)
    pts_l = np.zeros((0, 3), dtype=np.float64)
    if v_low is not None:
        raw_l, _ = v_low.unproject(z_min=0.14, z_max=1.50, in_left_base=True)
        if len(raw_l):
            raw_l = raw_l[arm_tree.query(raw_l)[0] > arm_margin]
            fit_l = fit_board_plane(raw_l, cfg)
            if fit_l is not None:
                fits["cam_low"] = fit_l
                pts_l = register_to_board(raw_l, fit_l, cfg)
            else:   # 校准不了的相机只用来看木板外（篮子、咖啡机），不参与找物体
                pts_l = raw_l[~in_board(raw_l, cfg, 0.02)]

    # 4. 竹篮与拱形提手（left_base）
    scene_pts = apply(cfg.T_left_board, np.vstack([pts_h, pts_l]))
    lo, hi = np.array([-0.05, -0.60, -0.04]), np.array([0.75, 0.25, 0.47])
    scene_pts = scene_pts[np.all((scene_pts > lo) & (scene_pts < hi), axis=1)]
    basket = analyze_basket(cfg, scene_pts)
    limit = float(cfg.basket["handle_z_fallback_m"]) + 0.06
    if basket.handle_max_z_m > limit:
        raise SensingError(
            f"竹篮上方 {basket.handle_max_z_m * 100:.0f}cm 处有东西（提手平时约 25cm），可能是人手或手臂。请离开后重拍。"
        )

    # 5. 木板上的全部物体
    found = _find_objects(cfg, v_high, height, pts_h, uv_h, pts_l, blocked, use_sam, fit_h, v_low, fits.get("cam_low"))
    objects = [o for o in found if o.graspable]
    skipped = [o for o in found if not o.graspable]
    space = SeenSpace()
    space.add_from_height(v_high, fit_h, clean_height(height, [o.mask_high for o in found], blocked), blocked, cfg, 0.006)
    if "cam_low" in fits:   # cam_low 没有轮廓可用，边缘拖影没清理，余量放大
        space.add(v_low, fits["cam_low"], v_low.depth_m, 0.004)

    # 6. 选目标：给了 --prompt 用 OWLv2 对应，否则选点云最多/最清晰的
    selected: DetectedObject | None = objects[0] if objects else None
    if objects and prompt.strip():
        hit = _match_prompt(cfg, v_high, objects, prompt.strip())
        if hit is not None:
            objects.remove(hit)
            objects.insert(0, hit)
            selected = hit

    return ScenePerception(
        objects=objects,
        selected=selected,
        basket=basket,
        scene_points_left=scene_pts,
        obstacle_points_left=_obstacle_points(cfg, scene_pts, objects + skipped, selected),
        robot_mask_high=blocked,
        skipped=skipped,
        board_fits=fits,
        space=space,
    )


def _match_prompt(cfg: BenchConfig, v_high: CameraView, objects: list[DetectedObject], prompt: str) -> DetectedObject | None:
    """用 OWLv2 在木板范围内找语言指定的物体，返回重合最好的那一个。"""
    H, W = v_high.depth_m.shape
    (bx0, bx1), (by0, by1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    corners = np.array([[x, y, z] for x in (bx0, bx1) for y in (by0, by1) for z in (0.0, 0.15)], dtype=np.float64)
    c_uv = v_high.project(corners)
    roi = (
        max(0, int(np.floor(c_uv[:, 0].min())) - 10),
        max(0, int(np.floor(c_uv[:, 1].min())) - 10),
        min(W - 1, int(np.ceil(c_uv[:, 0].max())) + 10),
        min(H - 1, int(np.ceil(c_uv[:, 1].max())) + 10),
    )
    hits = _detect_prompt_owlv2(v_high.rgb, prompt, roi)
    best, best_obj, best_score = 0.0, None, 0.0
    for obj in objects:
        ox1, oy1, ox2, oy2 = obj.bbox_high
        for (hx1, hy1, hx2, hy2), hsc in hits:
            inter = max(0, min(ox2, hx2) - max(ox1, hx1)) * max(0, min(oy2, hy2) - max(oy1, hy1))
            area = (ox2 - ox1) * (oy2 - oy1) + (hx2 - hx1) * (hy2 - hy1) - inter
            if inter / max(1, area) * hsc > best:
                best, best_obj, best_score = inter / max(1, area) * hsc, obj, hsc
    if best_obj is not None:
        best_obj.label = f"{prompt} ({best_score:.2f})"
    return best_obj

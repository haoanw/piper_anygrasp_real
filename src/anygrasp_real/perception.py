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

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .cameras import CameraView
from .collision import CollisionChecker, cells_of, close_to, one_per_cell
from .config import BenchConfig, apply
from .segment import (
    BoardFit,
    EDGE_M,
    SeenSpace,
    SensingError,
    background_height,
    board_visibility,
    check_light,
    clean_height,
    contrast,
    distance_to_outline,
    fit_board_plane,
    grow_to_full_height,
    hanging_cable,
    has_edge,
    hidden_continuation,
    in_board,
    polygon_mask,
    register_to_board,
    roi_polygon,
    sam_outlines,
    split_objects,
    surface_points,
)


@dataclasses.dataclass(eq=False)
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
    sure: bool = False             # 认轮廓的网络很有把握，这确实是一个东西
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
    def cut_off(self) -> str:
        """从 cam_high 画面的哪边伸出去了一截、形状看不全：左、右、上、下；全在画面里是空的。"""
        m = self.mask_high
        side, out = max((("左", m[:, 0]), ("右", m[:, -1]), ("上", m[0]), ("下", m[-1])), key=lambda e: int(e[1].sum()))
        return side if out.any() else ""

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
    """右边竹篮：每张照片现场量出来的篮口圆和提手（left_base）。"""

    found: bool                     # 看清了篮口；没看清就不能往里放
    center_xy_m: np.ndarray         # (2,) 篮口圆心
    radius_m: float
    rim_z_m: float
    handle_max_z_m: float
    handle_points_left: np.ndarray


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
    views_board: dict[str, CameraView] = dataclasses.field(default_factory=dict)  # 相机位姿换到木板坐标系的观测
    prompt_found: bool = True       # 指定了要抓什么时，有没有找到它（没找到就不选目标，不拿别的凑数）
    _solid: "Solid | None" = dataclasses.field(default=None, init=False, repr=False)          # replace() 出来的新场景会自己重算

    def solid(self, cfg: BenchConfig) -> "Solid":
        """能撞上的东西的点云，换着抓不同的目标时共用。"""
        if self._solid is None:
            self._solid = Solid(cfg, self.views_board, self.scene_points_left)
        return self._solid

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
    """从点云里量竹篮：篮沿高度、篮口的圆心和半径、提手。篮子被挪动几厘米也没关系；挪走了或看不清时 found=False。"""
    b = cfg.basket
    centre, radius, rim = np.asarray(b["center_xy_m"], dtype=np.float64), float(b["radius_m"]), float(b["rim_z_m"])
    pts = scene_pts_left[np.all(np.abs(scene_pts_left[:, :2] - centre) < radius + 0.09, axis=1) & (scene_pts_left[:, 2] > -0.025)]
    unknown = BasketAnalysis(False, centre, radius, rim, float(b["handle_z_m"]), np.zeros((0, 3)))
    if len(pts) < 500:
        return unknown
    lip = pts[np.abs(pts[:, 2] - rim) < 0.025]
    lip = lip[:: max(1, len(lip) // 4000)]
    if len(lip) < 200:
        return unknown

    # 粗找圆心：哪个位置能让最多方向上都有篮沿的点（篮子里已经放着的东西凑不出一整圈）
    g = np.arange(-0.08, 0.081, 0.016)
    tries = centre + np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    away = lip[None, :, :2] - tries[:, None]
    on = np.abs(np.linalg.norm(away, axis=2) - radius) < 0.010
    bins = ((np.arctan2(away[..., 1], away[..., 0]) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    seen = np.stack([(on & (bins == k)).sum(1) >= 3 for k in range(36)], axis=1).sum(1) + on.mean(1) - 20.0 * np.linalg.norm(tries - centre, axis=1)
    fit = np.array([*tries[int(np.argmax(seen))], radius])
    for reach in (0.018, 0.012):
        ring = lip[np.abs(np.linalg.norm(lip[:, :2] - fit[:2], axis=1) - fit[2]) < reach]
        if len(ring) < 100:
            return unknown
        fit = least_squares(lambda v: np.linalg.norm(ring[:, :2] - v[:2], axis=1) - v[2], fit, loss="soft_l1", f_scale=0.004).x
    around = ring[:, :2] - fit[:2]
    sectors = len(np.unique(((np.arctan2(around[:, 1], around[:, 0]) + np.pi) / (2 * np.pi) * 36).astype(int) % 36))
    if sectors < 24 or abs(fit[2] - radius) > 0.02 or np.linalg.norm(fit[:2] - centre) > 0.09:
        return unknown
    mine = pts[np.linalg.norm(pts[:, :2] - fit[:2], axis=1) < fit[2] + 0.01]
    top = float(np.percentile(mine[:, 2], 99.5))
    if top > rim + 0.05:        # 有提手：量篮沿高度时去掉提手的两只脚
        arch = mine[mine[:, 2] > top - 0.06, :2]
        across = np.linalg.svd(arch - arch.mean(0), full_matrices=False)[2][1]
        ring = ring[np.abs((ring[:, :2] - arch.mean(0)) @ across) > 0.025]
    rim = float(np.percentile(ring[:, 2], 92))
    return BasketAnalysis(True, fit[:2], float(fit[2]), rim, top, mine[mine[:, 2] > rim + 0.035])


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


class BoardSight:
    """手臂在某个姿态时，会挡住 cam_high 要看的地方的多大一部分。按画面的四分之一大小粗算，一次能算很多个姿态。"""

    SHRINK = 4

    def __init__(self, cfg: BenchConfig, checker: CollisionChecker, view: CameraView, things: list[np.ndarray] | None = None) -> None:
        """view 的相机位姿要在木板坐标系里。things: 要看的是这些物体（各是画面里的轮廓），不给就是整块木板。"""
        k = self.SHRINK
        self.cfg, self.checker = cfg, checker
        self.view = dataclasses.replace(view, fx=view.fx / k, fy=view.fy / k, cx=view.cx / k, cy=view.cy / k)
        self.size = (view.depth_m.shape[0] // k, view.depth_m.shape[1] // k)
        self.board = polygon_mask(self.size, roi_polygon(self.view, cfg, 0.0), roi_polygon(self.view, cfg, 0.06))
        if things:
            on = cv2.dilate(np.logical_or.reduce(things).astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8))[k // 2 :: k, k // 2 :: k] > 0
            self.board = on if on.any() else self.board

    def hidden(self, q: np.ndarray, opening_m: float, carried: np.ndarray | None = None) -> np.ndarray:
        """关节构型 (N, 6) → 被挡住的比例 (N,)。carried: 夹着的物体在 link6 坐标系里的点。"""
        H, W = self.size
        pts = apply(self.cfg.T_board_left, self.checker.arm_batch(q, opening_m, carried))
        uv = np.round(self.view.project(pts.reshape(-1, 3))).astype(np.int64).reshape(*pts.shape[:2], 2)
        ok = (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)
        m = np.zeros((len(q), H, W), dtype=np.uint8)
        n, i = np.nonzero(ok)
        m[n, uv[n, i, 1], uv[n, i, 0]] = 1
        wide = np.ones((5, 5), np.uint8)
        return np.array([(cv2.dilate(a, wide) > 0)[self.board].mean() for a in m])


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
    elif obj.height_m < float(cfg.board.get("min_graspable_height_m", 0.0025)):
        obj.graspable, obj.reason = False, f"太薄（约 {obj.height_m * 1000:.0f}mm），或透明导致测不到高度"
    return obj


def _shed_neighbours(height: np.ndarray, m: np.ndarray, others: np.ndarray, reach_px: int = 12, rise_m: float = 0.006) -> np.ndarray:
    """挨着更高的东西时，边上一圈的深度会被它带高，看着像一道能夹的薄墙。返回改正后的高度图：这一圈里比里面明显高的，换成里面最近处的高度。

    m: 这个物体的轮廓；others: 其他物体的轮廓。
    """
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach_px + 1, 2 * reach_px + 1))
    strip = m & (cv2.dilate(others.astype(np.uint8), disc) > 0)
    if not strip.any():
        return height
    known = np.isfinite(height)
    clean = m & ~strip & known
    if clean.sum() < 40:                 # 太小，整个都在边上：拿离得最远的四分之一当里面
        far = cv2.distanceTransform((~others).astype(np.uint8), cv2.DIST_L2, 3)
        clean = m & known & (far >= np.percentile(far[m], 75))
        if clean.sum() < 10:
            return height
        strip = m & ~clean
    share = np.maximum(cv2.blur(clean.astype(np.float32), (5, 5)), 1e-6)
    level = cv2.blur(np.where(clean, height, 0.0).astype(np.float32), (5, 5)) / share
    label = cv2.distanceTransformWithLabels((~clean).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)[1]
    inner = np.zeros(int(label.max()) + 1, np.float32)
    inner[label[clean]] = level[clean]
    inner = inner[label]
    tall = cv2.dilate(np.where(others & known, height, 0.0).astype(np.float32), disc)
    bled = strip & known & (np.where(known, height, 0.0) > inner + rise_m) & (tall > np.where(known, height, 0.0) - 0.003)
    return np.where(bled, inner, height).astype(height.dtype)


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
    sure: list[bool] = []
    if use_sam:
        try:
            outlines = sam_outlines(v_high, cfg, blocked)
            masks, sure = split_objects(v_high, cfg, outlines, height, blocked)
            groups = grow_to_full_height(masks, height, blocked)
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

    ground = background_height(v_high, cfg, height, groups, blocked)
    raw = height
    objects: list[DetectedObject] = []
    claimed_h = np.zeros(len(pts_h), dtype=bool)
    for k, m in enumerate(groups):
        mine = own_h == k
        height = _shed_neighbours(raw, m & ~blocked, (owner >= 0) & (owner != k) & ~m)
        bad = near_arm[uv_h[:, 1], uv_h[:, 0]] & (pts_h[:, 2] > 1.3 * clean_top[k])
        bad |= (height != raw)[uv_h[:, 1], uv_h[:, 0]] & np.isfinite(raw)[uv_h[:, 1], uv_h[:, 0]]
        claimed_h |= mine & bad
        mine &= ~bad
        p = pts_h[mine]
        seen = int((m & ~blocked).sum())
        if seen < 50:
            continue
        inside = in_board(p, cfg, 0.05) & (p[:, 2] < z_max)          # 伸出木板边的那一截也是它的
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
                    objects.append(dataclasses.replace(_make_object(cfg, p, m, valid_ratio=ratio), sure=sure[k]))
            continue
        # 轮廓高度取平滑后的 90 分位：薄物体单点噪声和厚度差不多大
        top = np.nanpercentile(height[m & ~blocked], 90)
        if (m & ~near_arm).sum() < 40:           # 全都紧贴着手臂的一小条：看不准是什么，等手臂让开再认
            continue
        p = p.copy()
        p[:, 2] = np.clip(p[:, 2], 0.001, None)
        if top < 0.008:
            p[:, 2] = np.minimum(p[:, 2], max(float(top), 0.001))
        else:
            p = _drop_isolated(np.vstack([p, side]), 0.008, 4)
        if len(p) < 30:
            continue
        obj = dataclasses.replace(_make_object(cfg, p, m, valid_ratio=ratio), sure=sure[k])
        free = m & ~blocked & ~(near_arm & (height > 1.3 * clean_top[k]))
        obj.surface = surface_points(v_high, fit_h, height, free, ground, holes=blocked)
        obj.hidden = hidden_continuation(v_high, fit_h, height, free, blocked | (m & ~free), v_low, fit_l)
        objects.append(obj)

    # 没有高度的轮廓必须和周围木板颜色明显不同，否则只是木纹。网络很有把握的不用：反光的薄东西照出木头的颜色，看着就和木板差不多
    silhouettes = np.logical_or.reduce(groups) if groups else np.zeros((H, W), dtype=bool)
    objects = [o for o in objects if o.sure or o.graspable and o.height_m > 0.008 or contrast(v_high, o.mask_high, blocked | silhouettes) > 4.0]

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
        if (m & ~near_arm).sum() < 40:
            continue
        # SAM 在这里什么都没看见。木板边上的假深度、刚拿走的东西在相机里留下的旧深度，颜色都和木板一样，边上也不陡
        lab = cv2.cvtColor(v_high.rgb_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        if not has_edge(m, lab, raw, blocked, rise=max(EDGE_M, 0.4 * float(np.percentile(p[:, 2], 90)))):
            continue
        objects.append(_make_object(cfg, p, m))

    objects.sort(key=lambda o: (not o.graspable, -len(o.points)))
    for i, o in enumerate(objects, start=1):
        o.object_id, o.label = i, f"board_object_{i}"
    return objects


def _beside_outline(view: CameraView, target: np.ndarray, pts: np.ndarray, reach_px: int = 14) -> np.ndarray:
    """哪些点在这台相机的画面里紧贴着目标的轮廓：D435 会在物体边缘拉出一串悬空的假点，它们不是障碍。"""
    H, W = view.depth_m.shape
    uv = np.round(view.project(target)).astype(np.int32)
    uv = uv[(uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)]
    if not len(uv):
        return np.zeros(len(pts), dtype=bool)
    lo = np.maximum(uv.min(0) - reach_px - 9, 0)          # 只画目标附近这一块
    w, h = np.minimum(uv.max(0) + reach_px + 10, [W, H]) - lo
    m = np.zeros((h, w), dtype=np.uint8)
    m[uv[:, 1] - lo[1], uv[:, 0] - lo[0]] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach_px + 1, 2 * reach_px + 1)))
    uv = np.round(view.project(pts)).astype(np.int32) - lo
    ok = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    ok[ok] = m[uv[ok, 1], uv[ok, 0]] > 0
    return ok


def _belongs(views: dict[str, CameraView], pts: np.ndarray, obj: DetectedObject, objects: list[DetectedObject]) -> np.ndarray:
    """哪些点（木板坐标系）是 obj 的，连同它边缘的拖影。挨着的其他物体的点不算。"""
    pad = np.array([0.026, 0.026, 0.018])
    mine = np.all((pts >= obj.low - pad) & (pts <= obj.high + pad), axis=1)
    body = obj.surface if obj.surface is not None and len(obj.surface) else obj.points
    around = np.flatnonzero(~mine & np.all((pts >= obj.low - 0.12) & (pts <= obj.high + 0.12), axis=1))
    for v in views.values():
        mine[around[_beside_outline(v, body, pts[around])]] = True
    others, near = [o.points for o in objects if o is not obj], 0.006
    if others and mine.any():
        idx, p = np.flatnonzero(mine), np.vstack(others)
        p = p[np.all((p > pts[idx].min(0) - near) & (p < pts[idx].max(0) + near), axis=1)]
        if len(p):
            d_other = cKDTree(p).query(pts[idx], distance_upper_bound=near)[0]
            idx, d_other = idx[d_other < near], d_other[d_other < near]
            mine[idx[d_other < cKDTree(obj.points).query(pts[idx])[0]]] = False
    return mine


class Solid:
    """场景里高出桌面、板面的点，每 6 毫米留一个。换一个要抓的目标时，只重算它周围那一块，结果和从头算一样。"""

    CELL_M, NEAR_M, ENOUGH = 0.006, 0.015, 4          # 15 毫米内凑不够 4 个点的，是飘在空中的噪点

    def __init__(self, cfg: BenchConfig, views: dict[str, CameraView], scene_pts_left: np.ndarray) -> None:
        pts = apply(cfg.T_board_left, scene_pts_left)
        keep = pts[:, 2] > 0.012 - float(cfg.safety["table_below_board_m"])
        keep &= ~(in_board(pts, cfg, 0.02) & (pts[:, 2] <= 0.007))
        self.views, left, pts = views, scene_pts_left[keep], pts[keep]
        k = cells_of(left, self.CELL_M)
        order = np.argsort(k, kind="stable")          # 同一格的排在一起，格子里还是原来的先后
        self.left, self.pts = left[order], pts[order]
        self.first = np.flatnonzero(np.diff(k[order], prepend=-1))          # 每一格的第一个点
        self.tree = cKDTree(self.left[self.first]) if len(left) else None
        self.around = self.tree.query_ball_point(self.left[self.first], r=self.NEAR_M, return_length=True) if len(left) else np.zeros(0, int)

    def but(self, obj: DetectedObject | None, objects: list[DetectedObject]) -> np.ndarray:
        """避障点云（left_base）：去掉要抓的 obj 的点，木板上的其他物体 objects 都留着。"""
        if self.tree is None or obj is None:
            return self.left[self.first[self.around >= self.ENOUGH]]
        n, c = len(self.left), np.arange(len(self.first))
        mine = _belongs(self.views, self.pts, obj, objects)
        now = np.minimum.reduceat(np.where(mine, n, np.arange(n)), self.first)          # 每一格里头一个不是 obj 的点；整格都是它的就没有了
        gone, new = c[now != self.first], c[(now != self.first) & (now < n)]
        count, there = self.around.copy(), now < n
        if len(new):
            count[new] = self.tree.query_ball_point(self.left[now[new]], r=self.NEAR_M, return_length=True)
        if len(gone):
            old = self.left[self.first[gone]]
            ask = np.flatnonzero(there & np.all((self.left[self.first] > old.min(0) - 2 * self.NEAR_M) & (self.left[self.first] < old.max(0) + 2 * self.NEAR_M), axis=1))
            p = self.left[now[ask]]
            count[ask] -= cKDTree(old).query_ball_point(p, r=self.NEAR_M, return_length=True)
            if len(new):
                count[ask] += cKDTree(self.left[now[new]]).query_ball_point(p, r=self.NEAR_M, return_length=True)
        return self.left[now[there & (count >= self.ENOUGH)]]


def surroundings(cfg: BenchConfig, checker: CollisionChecker, views: dict[str, CameraView], q: np.ndarray, opening_m: float) -> np.ndarray:
    """手臂周围的障碍点云（left_base）：去掉手臂本身和它边缘的拖影、桌面、板面。手臂停在半路要找路回去时用。"""
    arm = checker.all_arm_cloud(q, opening_m)
    out = []
    for v in views.values():
        pts, _ = v.unproject(z_min=0.14, z_max=1.50, in_left_base=True)
        pts = pts[np.all((pts > [-0.15, -0.60, -0.06]) & (pts < [0.75, 0.40, 0.50]), axis=1)]
        pts = pts[~close_to(arm, pts, 0.045)]
        out.append(pts[~_beside_outline(v, arm, pts)])
    return Solid(cfg, views, np.vstack(out)).but(None, [])


def retarget(cfg: BenchConfig, scene: ScenePerception, obj: DetectedObject) -> ScenePerception:
    """换一个目标物体：只重算避障点云，不重新拍照。"""
    return dataclasses.replace(scene, selected=obj, obstacle_points_left=scene.solid(cfg).but(obj, scene.objects + scene.skipped))


def without(cfg: BenchConfig, scene: ScenePerception, obj: DetectedObject) -> ScenePerception:
    """obj 已经拿走了：把它从场景里去掉，不重新拍照。"""
    pts = scene.scene_points_left
    mine = _belongs(scene.views_board, apply(cfg.T_board_left, pts), obj, scene.objects + scene.skipped)
    return dataclasses.replace(
        scene, scene_points_left=pts[~mine], objects=[o for o in scene.objects if o is not obj], skipped=[o for o in scene.skipped if o is not obj],
        selected=None if scene.selected is obj else scene.selected, space=scene.space.cleared("cam_high", obj.mask_high) if scene.space is not None else None,
    )


def patched(cfg: BenchConfig, now: ScenePerception, old: ScenePerception) -> ScenePerception:
    """手臂停在竹篮上方拍的：木板以外的（竹篮、咖啡机），还有这会儿被手臂挡住的地方，沿用上一次看到的。"""
    view, arm = now.views_board["cam_high"], now.robot_mask_high

    def look_at(pts_left: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pts = apply(cfg.T_board_left, pts_left)
        uv, hidden = np.round(view.project(pts)).astype(np.int32), np.zeros(len(pts), dtype=bool)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < arm.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < arm.shape[0])
        hidden[ok] = arm[uv[ok, 1], uv[ok, 0]]
        return in_board(pts, cfg, 0.03), hidden

    (on, hid), (on_old, hid_old) = look_at(now.scene_points_left), look_at(old.scene_points_left)
    space = SeenSpace()
    space.views = [*now.space.views, *((v, fit, np.where(arm, depth, np.nan), margin) for v, fit, depth, margin in old.space.views if v.name == "cam_high")]
    return dataclasses.replace(now, scene_points_left=np.vstack([now.scene_points_left[on & ~hid], old.scene_points_left[~on_old | hid_old]]), basket=old.basket, space=space)


def perceive_scene(
    cfg: BenchConfig,
    views: dict[str, CameraView],
    checker: CollisionChecker,
    q_cur: np.ndarray,
    opening_m: float,
    *,
    prompt: str = "",
    use_sam: bool = True,
    dark: bool = False,
    basket: BasketAnalysis | None = None,
) -> ScenePerception:
    """融合 cam_high + cam_low 实时 RGB-D，检测黄色木板上全部物体并分析右边竹篮。dark: 黑着灯也不管，只看点云。basket: 手臂正停在竹篮上方，看不清竹篮，用上一次量的。

    画面不可靠时抛 SensingError（手臂挡住木板、深度缺失、篮子上方有人手），由调用方重拍或提示。
    """
    # 相机位姿换到木板坐标系：下面所有点的 z 就是离木板上表面的高度
    views = {n: dataclasses.replace(v, T_left_cam=cfg.T_board_left @ v.T_left_cam) for n, v in views.items()}
    v_high = views["cam_high"]
    v_low = views.get("cam_low")
    if not dark:
        check_light(v_high)

    # 1. 剔除机械臂自身点云
    arm_cloud = apply(cfg.T_board_left, checker.all_arm_cloud(q_cur, opening_m))
    arm_margin = 0.040
    pts_h, uv_h = v_high.unproject(z_min=0.14, z_max=1.50, in_left_base=True)
    keep_h = ~close_to(arm_cloud, pts_h, arm_margin)
    blocked = _robot_mask(v_high, arm_cloud, uv_h[~keep_h])

    # 2. 画面是否可信
    free, depth_ok = board_visibility(v_high, cfg, blocked)
    if free < 0.55:
        raise SensingError(f"左臂挡住了木板。点「左臂回原位」让它让开（只看得到 {free * 100:.0f}%）")
    if depth_ok < 0.60:
        raise SensingError(f"看不清木板。相机刚打开，或者被挡住、反光了，等一下会自动再看（只有 {depth_ok * 100:.0f}% 的地方量得到）")
    pts_h, uv_h = pts_h[keep_h], uv_h[keep_h]
    fit_h = fit_board_plane(pts_h, cfg)
    if fit_h is None:
        raise SensingError("木板和标定对不上。板上东西太多，或者木板、相机被动过：先清掉一些东西，还不行就要重新标定")
    fits = {"cam_high": fit_h}

    # 3. 每台相机各自按实测板面校准高度，再融合
    height = _height_map(v_high, fit_h)
    cable = hanging_cable(v_high, cfg, height, blocked)
    if cable.any():                  # 手臂的线缆垂在木板上方：和手臂一样，不是东西，也不是障碍物
        on = cable[uv_h[:, 1], uv_h[:, 0]]
        arm_cloud = np.vstack([arm_cloud, pts_h[on][one_per_cell(pts_h[on], 0.02)]])
        blocked, pts_h, uv_h = blocked | cable, pts_h[~on], uv_h[~on]
    pts_h = register_to_board(pts_h, fit_h, cfg)
    pts_l = np.zeros((0, 3), dtype=np.float64)
    if v_low is not None:
        raw_l, _ = v_low.unproject(z_min=0.14, z_max=1.50, in_left_base=True)
        if len(raw_l):
            raw_l = raw_l[~close_to(arm_cloud, raw_l, arm_margin)]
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
    known, basket = basket, basket or analyze_basket(cfg, scene_pts)
    limit = float(cfg.basket["handle_z_m"]) + 0.06
    if known is None and basket.handle_max_z_m > limit:
        raise SensingError(
            f"竹篮上方有东西。可能是手或者手臂，拿开以后会自动再看（高 {basket.handle_max_z_m * 100:.0f}cm，提手平时约 25cm）"
        )

    # 5. 木板上的全部物体
    found = _find_objects(cfg, v_high, height, pts_h, uv_h, pts_l, blocked, use_sam, fit_h, v_low, fits.get("cam_low"))
    objects = [o for o in found if o.graspable]
    skipped = [o for o in found if not o.graspable]
    space = SeenSpace()
    masks = [o.mask_high for o in found]
    tidy = clean_height(height, masks, background_height(v_high, cfg, height, masks, blocked), blocked)
    space.add_from_height(v_high, fit_h, tidy, blocked, cfg, 0.006)
    if "cam_low" in fits:   # cam_low 没有轮廓可用，边缘拖影没清理，余量放大
        space.add(v_low, fits["cam_low"], v_low.depth_m, 0.004)

    # 6. 选目标：给了 --prompt 用 OWLv2 对应，否则选点云最多/最清晰的
    selected: DetectedObject | None = objects[0] if objects else None
    if objects and prompt.strip():
        selected = _match_prompt(cfg, v_high, objects, prompt.strip())
        if selected is not None:
            objects.remove(selected)
            objects.insert(0, selected)

    scene = ScenePerception(
        objects=objects,
        selected=selected,
        basket=basket,
        scene_points_left=scene_pts,
        obstacle_points_left=np.zeros((0, 3)),
        robot_mask_high=blocked,
        skipped=skipped,
        board_fits=fits,
        space=space,
        views_board=views,
        prompt_found=selected is not None or not prompt.strip(),
    )
    scene.obstacle_points_left = scene.solid(cfg).but(selected, objects + skipped)
    return scene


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

"""生成多视角可视化验收图：木板 ROI、分割掩码、6-DoF 抓取位姿、竹篮提手障碍与 3D 顶视/侧视间隙图。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .cameras import CameraView
from .config import BenchConfig, apply
from .grasp import GraspCandidate
from .kinematics import TCP_Z_M, TIP_Z_M
from .perception import BasketAnalysis, ScenePerception
from .planner import PlannedPickAndPlace


def _board_corners_left(cfg: BenchConfig) -> np.ndarray:
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    return apply(cfg.T_left_board, np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], dtype=np.float64))


def _draw_board(img: np.ndarray, view: CameraView, corners: np.ndarray, color: tuple[int, int, int], label: str) -> None:
    uv = np.round(view.project(corners)).astype(np.int32)
    cv2.polylines(img, [uv], isClosed=True, color=color, thickness=1)
    p = uv[0]
    cv2.putText(img, label, (max(4, p[0]), max(18, min(img.shape[0] - 8, p[1] - 6))), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


def _rim_left(b: BasketAnalysis) -> np.ndarray:
    a = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    return np.column_stack([b.center_xy_m + b.radius_m * np.column_stack([np.cos(a), np.sin(a)]), np.full(48, b.rim_z_m)])


def _draw_basket(img: np.ndarray, view: CameraView, b: BasketAnalysis, drop: np.ndarray | None) -> None:
    """篮口（没看清时画红色）、提手和投放点。"""
    H, W = img.shape[:2]
    if len(b.handle_points_left):
        for u, v in np.round(view.project(b.handle_points_left[::4])).astype(np.int32):
            if 0 <= u < W and 0 <= v < H:
                cv2.circle(img, (int(u), int(v)), 1, (0, 80, 255), -1)
    cv2.polylines(img, [np.round(view.project(_rim_left(b))).astype(np.int32)], True, (0, 220, 255) if b.found else (0, 0, 255), 1)
    if drop is not None:
        u, v = np.round(view.project(drop)).astype(np.int32)
        cv2.drawMarker(img, (int(u), int(v)), (0, 255, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(img, f"DROP z={drop[2] * 100:.1f}cm", (max(4, u - 50), max(20, v - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)


def _draw_grasp_fork(img: np.ndarray, view: CameraView, T_l6: np.ndarray, width_m: float, color=(0, 255, 255), thickness=2) -> None:
    """在相机图像上绘制 PiPER 平行夹爪指尖叉形与腕部相机朝向。"""
    R, t = T_l6[:3, :3], T_l6[:3, 3]
    half = width_m * 0.5
    pts_local = np.array(
        [
            [0.0, 0.0, 0.03],           # 0: wrist
            [0.0, 0.0, 0.075],          # 1: palm
            [0.0, -half, 0.075],        # 2: left finger base
            [0.0, -half, TIP_Z_M],      # 3: left tip
            [0.0, +half, 0.075],        # 4: right finger base
            [0.0, +half, TIP_Z_M],      # 5: right tip
            [0.0, 0.0, TCP_Z_M],        # 6: pinch center
            [-0.06, 0.0, 0.04],         # 7: wrist camera indicator (-X)
        ],
        dtype=np.float64,
    )
    pts_w = pts_local @ R.T + t
    uv = np.round(view.project(pts_w)).astype(np.int32)
    for a, b in ((0, 1), (2, 4), (2, 3), (4, 5)):
        cv2.line(img, tuple(uv[a]), tuple(uv[b]), color, thickness)
    cv2.circle(img, tuple(uv[6]), 4, (0, 0, 255), -1)
    cv2.line(img, tuple(uv[0]), tuple(uv[7]), (255, 0, 255), 2)


def render_overview(
    cfg: BenchConfig,
    views: dict[str, CameraView],
    scene: ScenePerception,
    candidates: list[GraspCandidate],
    plan: PlannedPickAndPlace | None,
    out_path: Path,
) -> Path:
    """渲染 2x2 诊断拼图：左上 cam_high 感知与抓取，右上 cam_low 侧面视角，左下顶视点云与提手，右下侧视高度剖面。"""
    v_high = views["cam_high"]
    v_low = views.get("cam_low")
    H, W = v_high.rgb_bgr.shape[:2]

    # --- 1. 左上：cam_high 标注 ---
    p_high = v_high.rgb_bgr.copy()
    # 半透明标出机械臂自排除区域
    p_high[scene.robot_mask_high] = (p_high[scene.robot_mask_high] * 0.55 + np.array([80, 0, 80]) * 0.45).astype(np.uint8)
    _draw_board(p_high, v_high, _board_corners_left(cfg), (0, 220, 255), "Board ROI")
    # 标出所有检测到的物体
    for obj in scene.objects:
        is_sel = scene.selected is not None and obj.object_id == scene.selected.object_id
        col = (0, 255, 0) if is_sel else (200, 180, 0)
        p_high[obj.mask_high] = (p_high[obj.mask_high] * 0.65 + np.array(col) * 0.35).astype(np.uint8)
        x1, y1, x2, y2 = obj.bbox_high
        cv2.rectangle(p_high, (x1, y1), (x2, y2), col, 2)
        cv2.putText(p_high, f"{obj.label} h={obj.height_m*100:.1f}cm", (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    for obj in scene.skipped:       # 看得到但抓不了的：红色
        p_high[obj.mask_high] = (p_high[obj.mask_high] * 0.65 + np.array([0, 0, 255]) * 0.35).astype(np.uint8)

    drop_3d = plan.drop_xyz_m if plan is not None else None
    _draw_basket(p_high, v_high, scene.basket, drop_3d)

    # 标出选中抓取夹爪
    if plan is not None:
        _draw_grasp_fork(p_high, v_high, plan.T_left_link6_grasp, plan.open_width_m, color=(0, 255, 255), thickness=2)
        cv2.putText(
            p_high,
            f"PLAN OK [{plan.candidate.source}] sc={plan.candidate.score:.2f} w={plan.candidate.width_m*1000:.0f}mm clr={plan.min_obs_clearance_mm:.0f}mm",
            (8, H - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (0, 255, 0),
            2,
        )
    else:
        cv2.putText(p_high, f"NO FEASIBLE PLAN (cands={len(candidates)})", (8, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 255), 2)

    # --- 2. 右上：cam_low 侧面标注 ---
    if v_low is not None:
        p_low = v_low.rgb_bgr.copy()
        _draw_basket(p_low, v_low, scene.basket, drop_3d)
        if plan is not None:
            _draw_grasp_fork(p_low, v_low, plan.T_left_link6_grasp, plan.open_width_m, color=(0, 255, 255), thickness=2)
        cv2.putText(
            p_low,
            f"cam_low | rim={scene.basket.rim_z_m*100:.1f}cm handle={scene.basket.handle_max_z_m*100:.1f}cm",
            (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )
    else:
        p_low = np.zeros((H, W, 3), dtype=np.uint8)

    # --- 3. 左下：顶视 XY 地图（left_base 坐标系）---
    top_map = np.full((H, W, 3), 24, dtype=np.uint8)

    def xy_to_px(x: float, y: float) -> tuple[int, int]:
        # y 从 +0.20 (左) 到 -0.58 (右)，x 从 0.62 (上) 到 -0.10 (下)
        px = int(round((0.20 - y) / 0.78 * (W - 40) + 20))
        py = int(round((0.62 - x) / 0.72 * (H - 40) + 20))
        return px, py

    for pt in scene.obstacle_points_left[::2]:
        px, py = xy_to_px(pt[0], pt[1])
        if 0 <= px < W and 0 <= py < H:
            top_map[py, px] = (110, 110, 110)
    for pt in scene.basket.handle_points_left[::2]:
        px, py = xy_to_px(pt[0], pt[1])
        if 0 <= px < W and 0 <= py < H:
            cv2.circle(top_map, (px, py), 2, (0, 100, 255), -1)
    if scene.selected is not None:
        for pt in scene.selected.points_left[::3]:
            px, py = xy_to_px(pt[0], pt[1])
            if 0 <= px < W and 0 <= py < H:
                cv2.circle(top_map, (px, py), 2, (0, 255, 0), -1)
    # 画木板 ROI 与左臂原点
    bx0, bx1 = cfg.board["x_range_m"]
    by0, by1 = cfg.board["y_range_m"]
    p1, p2 = xy_to_px(bx1, by1), xy_to_px(bx0, by0)
    cv2.rectangle(top_map, p1, p2, (0, 220, 255), 2)
    cv2.circle(top_map, xy_to_px(0.0, 0.0), 8, (255, 255, 255), -1)
    cv2.putText(top_map, "LeftBase(0,0)", (xy_to_px(0.0, 0.0)[0] + 10, xy_to_px(0.0, 0.0)[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    # 画右臂边界线 y = -0.42
    ya = xy_to_px(0.60, float(cfg.safety["other_arm_y_limit_m"]))
    yb = xy_to_px(-0.05, float(cfg.safety["other_arm_y_limit_m"]))
    cv2.line(top_map, ya, yb, (0, 0, 220), 2)
    cv2.polylines(top_map, [np.array([xy_to_px(x, y) for x, y, _ in _rim_left(scene.basket)])], True, (0, 220, 255) if scene.basket.found else (0, 0, 255), 1)
    if drop_3d is not None:
        cv2.drawMarker(top_map, xy_to_px(drop_3d[0], drop_3d[1]), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
    cv2.putText(top_map, "Top-Down XY (green=target, orange=basket handle, red=right-arm limit)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1)

    # --- 4. 右下：前视 YZ 高度剖面（展示物体、竹篮提手高度与投放轨迹高度）---
    side_map = np.full((H, W, 3), 24, dtype=np.uint8)

    def yz_to_px(y: float, z: float) -> tuple[int, int]:
        px = int(round((0.20 - y) / 0.78 * (W - 40) + 20))
        py = int(round((0.46 - z) / 0.54 * (H - 40) + 20))
        return px, py

    # 桌面与木板高度线
    c = _board_corners_left(cfg)
    lo, hi = (c[0] + c[1]) / 2.0, (c[2] + c[3]) / 2.0            # y 小的一边、y 大的一边
    drop = float(cfg.safety["table_below_board_m"])
    slope = (hi[2] - lo[2]) / (hi[1] - lo[1])
    at = lambda y: lo[2] + slope * (y - lo[1]) - drop            # noqa: E731
    cv2.line(side_map, yz_to_px(0.20, at(0.20)), yz_to_px(-0.58, at(-0.58)), (90, 90, 90), 1)
    cv2.line(side_map, yz_to_px(hi[1], hi[2]), yz_to_px(lo[1], lo[2]), (0, 220, 255), 3)
    for pt in scene.obstacle_points_left[::2]:
        px, py = yz_to_px(pt[1], pt[2])
        if 0 <= px < W and 0 <= py < H:
            side_map[py, px] = (120, 120, 120)
    for pt in scene.basket.handle_points_left[::2]:
        px, py = yz_to_px(pt[1], pt[2])
        if 0 <= px < W and 0 <= py < H:
            cv2.circle(side_map, (px, py), 2, (0, 100, 255), -1)
    if scene.selected is not None:
        for pt in scene.selected.points_left[::3]:
            px, py = yz_to_px(pt[1], pt[2])
            if 0 <= px < W and 0 <= py < H:
                cv2.circle(side_map, (px, py), 2, (0, 255, 0), -1)
    if drop_3d is not None:
        cv2.drawMarker(side_map, yz_to_px(drop_3d[1], drop_3d[2]), (0, 255, 255), cv2.MARKER_CROSS, 14, 2)
    cv2.putText(side_map, f"Front YZ Profile | rim={scene.basket.rim_z_m * 100:.1f}cm handle={scene.basket.handle_max_z_m * 100:.1f}cm", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 230, 230), 1)

    grid = np.vstack([np.hstack([p_high, p_low]), np.hstack([top_map, side_map])])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid)
    return out_path

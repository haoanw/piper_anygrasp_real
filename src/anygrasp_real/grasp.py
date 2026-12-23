"""真机 6-DoF 任意物体抓取位姿推理：Contact-GraspNet PyTorch（默认）+ 几何多角度切片兜底 + AnyGrasp 插件口。"""

from __future__ import annotations

import dataclasses
import gc
import sys
from pathlib import Path

import numpy as np

from . import THIRD_PARTY_DIR
from .cameras import CameraView
from .config import BenchConfig
from .perception import DetectedObject


@dataclasses.dataclass
class GraspCandidate:
    """统一 6-DoF 抓取候选（left_base 坐标系）。

    轴向约定（与 Contact-GraspNet 对齐）：
    - T_left_grasp[:3, 0] = 夹爪开合轴（closing axis）
    - T_left_grasp[:3, 1] = 掌面正交轴（orth axis）
    - T_left_grasp[:3, 2] = 接近轴（approach axis，从腕部指向指尖）
    - center_left         = 两指垫夹持中心（left_base，米）
    - width_m             = 预测夹爪开合宽度（米）
    """

    T_left_grasp: np.ndarray
    center_left: np.ndarray
    width_m: float
    score: float
    source: str


class ContactGraspNetEstimator:
    """运行本地 Contact-GraspNet PyTorch 模型（RTX 4090 GPU），融合 cam_high + cam_low 点云。"""

    PANDA_TCP_OFFSET_M = 0.1034

    def __init__(
        self,
        repo_dir: Path | None = None,
        forward_passes: int = 4,
    ) -> None:
        self.repo_dir = (repo_dir or (THIRD_PARTY_DIR / "contact_graspnet_pytorch")).resolve()
        self.checkpoint_dir = self.repo_dir / "checkpoints" / "contact_graspnet"
        self.forward_passes = forward_passes

    def propose(
        self,
        cfg: BenchConfig,
        views: dict[str, CameraView],
        obj: DetectedObject,
        scene_pts_left: np.ndarray,
        max_width_m: float = 0.092,
    ) -> list[GraspCandidate]:
        for p in (str(self.repo_dir), str(self.repo_dir / "contact_graspnet_pytorch")):
            if p not in sys.path:
                sys.path.insert(0, p)

        import config_utils
        import torch
        from checkpoints import CheckpointIO
        from contact_grasp_estimator import GraspEstimator

        board_z = float(cfg.board["surface_z_m"])
        tgt_pts = obj.points_left
        if len(tgt_pts) < 30:
            return []

        # 裁剪木板附近的工作区场景点，提升 CGN 点云采样密度
        bx0, bx1 = cfg.board["x_range_m"]
        by0, by1 = cfg.board["y_range_m"]
        near = (
            (scene_pts_left[:, 0] >= bx0 - 0.12)
            & (scene_pts_left[:, 0] <= bx1 + 0.12)
            & (scene_pts_left[:, 1] >= by0 - 0.12)
            & (scene_pts_left[:, 1] <= by1 + 0.12)
            & (scene_pts_left[:, 2] >= board_z - 0.03)
            & (scene_pts_left[:, 2] <= board_z + 0.40)
        )
        ws_pts = scene_pts_left[near]
        if len(ws_pts) < 200:
            ws_pts = scene_pts_left

        rng = np.random.default_rng(0)
        if len(ws_pts) > 20000:
            ws_pts = ws_pts[rng.choice(len(ws_pts), 20000, replace=False)]
        if len(tgt_pts) > 4096:
            tgt_sample = tgt_pts[rng.choice(len(tgt_pts), 4096, replace=False)]
        else:
            tgt_sample = tgt_pts

        t_min = obj.bbox_min_left - np.array([0.028, 0.028, 0.015])
        t_max = obj.bbox_max_left + np.array([0.028, 0.028, 0.025])

        global_config = config_utils.load_config(str(self.checkpoint_dir), batch_size=self.forward_passes)
        estimator = GraspEstimator(global_config)
        ckpt_io = CheckpointIO(checkpoint_dir=str(self.checkpoint_dir / "checkpoints"), model=estimator.model)
        ckpt_io.load("model.pt")
        estimator.model.eval()

        candidates: list[GraspCandidate] = []
        eval_views = [views["cam_high"]]
        if "cam_low" in views:
            eval_views.append(views["cam_low"])

        with torch.inference_mode():
            for view in eval_views:
                T_lc = view.T_left_cam
                T_cl = np.linalg.inv(T_lc)
                R_cl, t_cl = T_cl[:3, :3], T_cl[:3, 3]
                pc_full_cam = (ws_pts @ R_cl.T + t_cl).astype(np.float32)
                pc_tgt_cam = (tgt_sample @ R_cl.T + t_cl).astype(np.float32)
                if len(pc_tgt_cam) < 30:
                    continue
                pred_grasps_cam, scores, _, widths = estimator.predict_scene_grasps(
                    pc_full_cam,
                    pc_segments={1: pc_tgt_cam},
                    local_regions=True,
                    filter_grasps=True,
                    forward_passes=self.forward_passes,
                )
                for T_cam, sc, w in zip(pred_grasps_cam.get(1, []), scores.get(1, []), widths.get(1, [])):
                    T_cam = np.asarray(T_cam, dtype=np.float64)
                    if not np.isfinite(T_cam).all() or abs(np.linalg.det(T_cam[:3, :3]) - 1.0) > 1e-2:
                        continue
                    width_m = float(w)
                    # 过滤 CGN 容易出现的 9mm 空心边缘退化夹取与超限宽度
                    if width_m < 0.012 or width_m > max_width_m:
                        continue
                    T_l = T_lc @ T_cam
                    z_app = T_l[:3, 2]
                    # 禁止从板子下方往上顶的抓取（允许水平侧抓 z_app[2] <= 0.15）
                    if z_app[2] > 0.15:
                        continue
                    center_l = T_l[:3, 3] + self.PANDA_TCP_OFFSET_M * z_app
                    if center_l[2] < board_z + 0.008:
                        continue
                    if np.any(center_l < t_min) or np.any(center_l > t_max):
                        continue
                    candidates.append(
                        GraspCandidate(
                            T_left_grasp=T_l,
                            center_left=center_l,
                            width_m=width_m,
                            score=float(sc),
                            source=f"contact_graspnet:{view.name}",
                        )
                    )

        del estimator, ckpt_io
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        candidates.sort(key=lambda g: -g.score)
        return candidates


class GeometricGraspEstimator:
    """多角度 3D 几何反极抓取兜底（当深度缺失或 CGN 候选被 IK/避障全部过滤时自动补位）。"""

    def propose(self, cfg: BenchConfig, obj: DetectedObject, max_width_m: float = 0.092) -> list[GraspCandidate]:
        pts = obj.points_left
        if len(pts) < 40:
            return []
        board_z = float(cfg.board["surface_z_m"])
        xy = pts[:, :2]
        c_xy = np.median(xy, axis=0)
        cov = np.cov((xy - c_xy).T)
        if cov.ndim < 2 or not np.isfinite(cov).all():
            return []
        _, eigvecs = np.linalg.eigh(cov)
        minor, major = eigvecs[:, 0], eigvecs[:, 1]

        z_top = float(np.percentile(pts[:, 2], 97))
        height = max(0.01, z_top - board_z)
        # 左臂基座在 left_base 原点 (0, 0)
        to_obj = c_xy / max(float(np.linalg.norm(c_xy)), 1e-6)
        side_xy = np.array([-to_obj[1], to_obj[0]], dtype=np.float64)

        out: list[GraspCandidate] = []
        # 1. 高物体（如饮料盒、水瓶）：前倾/水平侧抓（PiPER 手腕最舒适）
        if height > 0.095:
            for frac in (0.55, 0.42, 0.68):
                z_sl = board_z + frac * height
                sel = np.abs(pts[:, 2] - z_sl) < 0.022
                if sel.sum() < 15:
                    continue
                s_xy = pts[sel, :2]
                proj = (s_xy - s_xy.mean(0)) @ side_xy
                w = float(np.percentile(proj, 97) - np.percentile(proj, 3))
                if not (0.010 <= w <= max_width_m):
                    continue
                c_xy_sl = np.array([float(s_xy[:, 0].mean()), float(s_xy[:, 1].mean())], dtype=np.float64)
                # 单侧深度可见（如白色包装盒仅右侧有深度）时，沿物体内部（+Y远离相机）补 1.2cm 中心偏置
                if w < 0.038:
                    c_xy_sl[1] += 0.012
                center = np.array([c_xy_sl[0], c_xy_sl[1], z_sl], dtype=np.float64)
                for pitch_deg in (25.0, 40.0, 12.0):
                    rad = np.deg2rad(pitch_deg)
                    app = np.array([to_obj[0] * np.cos(rad), to_obj[1] * np.cos(rad), -np.sin(rad)], dtype=np.float64)
                    app /= np.linalg.norm(app)
                    close = np.array([side_xy[0], side_xy[1], 0.0], dtype=np.float64)
                    close -= np.dot(close, app) * app
                    close /= np.linalg.norm(close)
                    orth = np.cross(app, close)
                    orth /= np.linalg.norm(orth)
                    T = np.eye(4, dtype=np.float64)
                    T[:3, 0] = close
                    T[:3, 1] = orth
                    T[:3, 2] = app
                    T[:3, 3] = center - 0.1034 * app
                    out.append(GraspCandidate(T, center, min(w + 0.012, max_width_m), 0.25 - 0.3 * abs(frac - 0.55), "geometric_side"))

        # 2. 通用斜俯抓（适配低矮/扁平/任意形状物体，倾斜 25°~55° 避免 J5 撞限位）
        for axis_close in (minor, major):
            proj_c = (xy - c_xy) @ axis_close
            w = float(np.percentile(proj_c, 96) - np.percentile(proj_c, 4))
            if not (0.008 <= w <= max_width_m):
                continue
            z_mid = board_z + max(0.012, min(0.55 * height, max(0.012, height - 0.006)))
            center = np.array([float(c_xy[0]), float(c_xy[1]), z_mid], dtype=np.float64)
            for tilt_deg in (0.0, 10.0, 18.0, 28.0):
                rad = np.deg2rad(tilt_deg)
                app = np.array([to_obj[0] * np.sin(rad), to_obj[1] * np.sin(rad), -np.cos(rad)], dtype=np.float64)
                app /= np.linalg.norm(app)
                close = np.array([axis_close[0], axis_close[1], 0.0], dtype=np.float64)
                close -= np.dot(close, app) * app
                nc = np.linalg.norm(close)
                if nc < 1e-4:
                    continue
                close /= nc
                orth = np.cross(app, close)
                orth /= np.linalg.norm(orth)
                T = np.eye(4, dtype=np.float64)
                T[:3, 0] = close
                T[:3, 1] = orth
                T[:3, 2] = app
                T[:3, 3] = center - 0.1034 * app
                # 越接近垂直顶抓（tilt_deg 越小）得分越高，避免平铲木板
                vertical_bonus = 0.08 * np.cos(rad)
                out.append(GraspCandidate(T, center, min(w + 0.012, max_width_m), 0.20 + vertical_bonus - 0.25 * w, "geometric_top"))

        out.sort(key=lambda g: -g.score)
        return out

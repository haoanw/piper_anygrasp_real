"""任意物体的抓取候选：枚举采样 + 物理仿真拟合出来的打分（sampler.py），可选再加 Contact-GraspNet 的候选一起打分。"""

from __future__ import annotations

import dataclasses
import functools
import sys
from pathlib import Path

import numpy as np

from . import THIRD_PARTY_DIR
from .cameras import CameraView
from .collision import Cloud, one_per_cell
from .config import RIM_M, BenchConfig, apply
from .kinematics import TCP_Z_M, TIP_Z_M, PiperKinematics
from .perception import DetectedObject, ScenePerception
from .sampler import MAX_WIDTH_M, Around, GraspSampler, ObjectSolid, worth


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
    score: float                       # sampler 给出的是预计成功率 0~1
    source: str
    stir: float = 0.0                  # 会碰动别的物体的概率
    fall: float = 0.0                  # 会有东西掉下木板的概率
    open_width_m: float | None = None  # 伸下去之前该张多大；None 时由规划器定
    flips: tuple[int, ...] = (1, -1)   # 腕部相机在哪一侧时不会碰到物体

    @property
    def worth(self) -> float:
        """这一抓划不划算：抓不起来只是白跑一趟，把东西弄下木板就捡不回来了。"""
        return worth(self.score, self.stir, self.fall)

    @property
    def closing(self) -> np.ndarray:
        return self.T_left_grasp[:3, 0]

    @property
    def approach(self) -> np.ndarray:
        return self.T_left_grasp[:3, 2]

    @property
    def tip_left(self) -> np.ndarray:
        """两指尖的中点。"""
        return self.center_left + (TIP_Z_M - TCP_Z_M) * self.approach

    def link6_pose(self, flip: int) -> np.ndarray:
        """link6 位姿（Y=开合轴，Z=接近轴，-X=腕部相机一侧）。"""
        T = np.eye(4)
        y = float(flip) * self.closing
        T[:3, :3] = np.column_stack([np.cross(y, self.approach), y, self.approach])
        T[:3, 3] = self.tip_left - TIP_Z_M * self.approach
        return T


def _narrowest_m(solid: ObjectSolid) -> float:
    """从上往下看，物体最窄方向的宽度。"""
    occ = np.argwhere(solid.height_map > 0) * solid.cell
    if len(occ) < 2:
        return 0.0
    a = np.radians(np.arange(0, 180, 5))
    proj = occ @ np.stack([np.cos(a), np.sin(a)])
    return float((proj.max(0) - proj.min(0)).min() + solid.cell)




def solid_of(cfg: BenchConfig, scene: ScenePerception, obj: DetectedObject) -> ObjectSolid:
    """物体填实以后的外形，连同它周围的情况。"""
    pts = lambda o: o.surface if o.surface is not None and len(o.surface) >= 30 else o.points        # noqa: E731
    others = [pts(o) for o in (*scene.objects, *scene.skipped) if o is not obj and not (o.mask_high & obj.mask_high).sum() > 0.8 * o.mask_high.sum()]
    near = np.vstack(others) if others else np.zeros((0, 3))
    near = near[np.all(np.abs(near[:, :2] - np.clip(near[:, :2], obj.low[:2], obj.high[:2])) < 0.16, axis=1)]
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    around = Around(near[one_per_cell(near, 0.003)] if len(near) else near, (x0 - RIM_M, x1 + RIM_M, y0 - RIM_M, y1 + RIM_M), cfg.T_board_left[:2, 3])
    return ObjectSolid(pts(obj), hidden=obj.hidden, space=scene.space, around=around)


def neighbours(cfg: BenchConfig, scene: ScenePerception, body_left: np.ndarray, reach_m: float = 0.16) -> Cloud | None:
    """物体周围的其他东西（木板坐标系）。"""
    p = scene.obstacle_points_left
    if not len(p) or not len(body_left):
        return None
    p = p[np.all((p > body_left.min(0) - reach_m) & (p < body_left.max(0) + reach_m), axis=1)]
    return Cloud(apply(cfg.T_board_left, p)) if len(p) >= 10 else None


@dataclasses.dataclass
class Proposals:
    """一个物体的抓取候选（从好到坏），以及填实后的物体外形（搬运避障用，left_base）。"""

    candidates: list[GraspCandidate]
    body_left: np.ndarray
    reason: str = ""               # 一个候选都没有时的原因


def propose_grasps(
    cfg: BenchConfig, kin: PiperKinematics, scene: ScenePerception, obj: DetectedObject,
    *, keep: int = 60, extra: list[GraspCandidate] | None = None, solid: ObjectSolid | None = None,
) -> Proposals:
    """为一个物体生成并排好序的抓取候选。extra: 其他模型给的候选，用同一套标准打分。solid: 算好了的 solid_of()。"""
    solid = solid or solid_of(cfg, scene, obj)
    sampler = GraspSampler(cfg, kin)
    R, tip = sampler.sample(solid)
    if extra:
        A = cfg.T_board_left
        Rx = np.array([A[:3, :3] @ np.column_stack([np.cross(g.closing, g.approach), g.closing, g.approach]) for g in extra])
        R, tip = np.concatenate([R, Rx]), np.concatenate([tip, apply(A, np.array([g.tip_left for g in extra]))])
    T = cfg.T_left_board
    body = apply(T, solid.V)
    if len(R):
        Rk, ev, odds = sampler.rank(solid, R, tip, keep, neighbours(cfg, scene, body))
    if not len(R) or not len(Rk):
        narrow = _narrowest_m(solid)
        if narrow > MAX_WIDTH_M:
            return Proposals([], body, f"每个方向都比夹爪宽（最窄 {narrow * 1000:.0f}mm，夹爪最多夹 {MAX_WIDTH_M * 1000:.0f}mm），也没有能夹的边")
        return Proposals([], body, "没有找到夹得稳的位置")
    out = []
    for i in range(len(Rk)):
        r = T[:3, :3] @ Rk[i]
        G = np.eye(4)
        G[:3, :3] = np.column_stack([r[:, 1], np.cross(r[:, 2], r[:, 1]), r[:, 2]])
        centre = apply(T, ev.tip[i]) - (TIP_Z_M - TCP_Z_M) * r[:, 2]
        G[:3, 3] = centre - ContactGraspNetEstimator.PANDA_TCP_OFFSET_M * r[:, 2]
        flips = tuple(f for f, ok in zip((1, -1), ev.camera_ok[i]) if ok)
        out.append(GraspCandidate(G, centre, float(ev.width[i]), float(odds[i, 0]), "sampler", float(odds[i, 1]), float(odds[i, 2]), float(ev.opening[i]), flips))
    return Proposals(out, body)


def side_input(centre_cam: np.ndarray, camera: str) -> np.ndarray:
    """微调过的 GraspNet 输出头多看的 4 个数：物体中心在相机坐标系里的位置（米，去掉常数）、是哪台相机。
    两台相机都固定在台面上，所以这等于告诉网络物体离手臂多远、哪些方向够得着。"""
    return np.r_[(np.asarray(centre_cam, dtype=np.float64) - [0.0, 0.0, 0.65]) * 5.0, float(camera == "cam_low")].astype(np.float32)


class ContactGraspNetEstimator:
    """运行本地 Contact-GraspNet PyTorch 模型，融合 cam_high + cam_low 点云。没有显卡时用 CPU。weights: 微调过的权重文件。"""

    PANDA_TCP_OFFSET_M = 0.1034

    def __init__(self, repo_dir: Path | None = None, forward_passes: int = 4, weights: Path | None = None) -> None:
        self.repo_dir = (repo_dir or (THIRD_PARTY_DIR / "contact_graspnet_pytorch")).resolve()
        self.checkpoint_dir = self.repo_dir / "checkpoints" / "contact_graspnet"
        self.weights = weights or self.checkpoint_dir / "checkpoints" / "model.pt"
        self.forward_passes = forward_passes
        self.wide = False
        self.side = None

    @functools.cached_property
    def estimator(self):
        for p in (str(self.repo_dir), str(self.repo_dir / "contact_graspnet_pytorch")):
            if p not in sys.path:
                sys.path.insert(0, p)
        import config_utils
        import torch
        from contact_grasp_estimator import GraspEstimator

        est = GraspEstimator(config_utils.load_config(str(self.checkpoint_dir), batch_size=self.forward_passes))
        # 权重文件里除了张量还存了一个 numpy 数值，只放行这几个类型
        allowed = [(np.float64(0).__reduce__()[0], "numpy.core.multiarray.scalar"), np.dtype, type(np.dtype("float64"))]
        with torch.serialization.safe_globals(allowed):
            state = torch.load(self.weights, map_location=est.device, weights_only=True)
        if state.get("wide_heads"):
            self.widen_heads(est.model)
        est.model.load_state_dict(state["model"])
        est.model.eval()
        return est

    def widen_heads(self, model) -> None:
        """四个输出头多接 side_input 的 4 个数。新加的权重从 0 开始，刚改完时输出和原来一样。用之前先设好 self.side (B, 4)。"""
        import torch

        for name in ("grasp_dir_head", "grasp_approach_head", "grasp_offset_head", "binary_seg_head"):
            head = getattr(model, name)
            old = head[0]
            new = torch.nn.Conv1d(old.in_channels + 4, old.out_channels, 1).to(old.weight.device)
            with torch.no_grad():
                new.weight.zero_()
                new.weight[:, : old.in_channels] = old.weight
                new.bias.copy_(old.bias)
            head[0] = new
            head.register_forward_pre_hook(lambda m, a: (torch.cat([a[0], self.side[:, :, None].expand(len(a[0]), -1, a[0].shape[2])], 1),))
        self.wide = True

    def propose(
        self,
        cfg: BenchConfig,
        views: dict[str, CameraView],
        obj: DetectedObject,
        scene_pts_left: np.ndarray,
        max_width_m: float = 0.092,
    ) -> list[GraspCandidate]:
        import torch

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
                model = self.estimator.model
                centre = (obj.bbox_min_left + obj.bbox_max_left) / 2.0
                self.side = torch.tensor(side_input(R_cl @ centre + t_cl, view.name)[None], device=next(model.parameters()).device)
                pred_grasps_cam, scores, _, widths = self.estimator.predict_scene_grasps(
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

        candidates.sort(key=lambda g: -g.score)
        return candidates

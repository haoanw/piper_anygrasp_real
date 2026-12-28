"""任意物体的抓取候选：枚举采样 + 物理仿真拟合出来的打分（sampler.py）。"""

from __future__ import annotations

import dataclasses

import numpy as np

from .collision import Cloud, one_per_cell
from .config import RIM_M, BenchConfig, apply
from .kinematics import TCP_Z_M, TIP_Z_M, PiperKinematics
from .perception import DetectedObject, ScenePerception
from .sampler import MAX_WIDTH_M, Around, GraspSampler, ObjectSolid, worth


@dataclasses.dataclass
class GraspCandidate:
    """统一 6-DoF 抓取候选（left_base 坐标系）。

    轴向约定：
    - T_left_grasp[:3, 0] = 夹爪开合轴（closing axis）
    - T_left_grasp[:3, 1] = 掌面正交轴（orth axis）
    - T_left_grasp[:3, 2] = 接近轴（approach axis，从腕部指向指尖）
    - T_left_grasp[:3, 3] = center_left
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
    *, keep: int = 60, solid: ObjectSolid | None = None,
) -> Proposals:
    """为一个物体生成并排好序的抓取候选。solid: 算好了的 solid_of()。"""
    solid = solid or solid_of(cfg, scene, obj)
    sampler = GraspSampler(cfg, kin)
    R, tip = sampler.sample(solid)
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
        G[:3, 3] = centre = apply(T, ev.tip[i]) - (TIP_Z_M - TCP_Z_M) * r[:, 2]
        flips = tuple(f for f, ok in zip((1, -1), ev.camera_ok[i]) if ok)
        out.append(GraspCandidate(G, centre, float(ev.width[i]), float(odds[i, 0]), "sampler", float(odds[i, 1]), float(odds[i, 2]), float(ev.opening[i]), flips))
    return Proposals(out, body)

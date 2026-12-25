"""抓起木板上的物体、越过竹篮提手放进右边竹篮：按打分从高到低逐个试抓法，返回第一个全程走得通的。

全程 = 从出发的位置到物体上方 → 直线伸下去 → 直线抬起 → 带着物体到篮子上方 → 下降松手 → 往上退出来，停在篮子上方。
下一个物体直接从篮子上方出发，不用先回原位；也查过从篮子上方能回到拍照位。拐角磨圆，中途不停。
每一段都按手臂真实外形、夹着的物体的真实形状，对照固定障碍和实时点云检查。
"""

from __future__ import annotations

import collections
import dataclasses
import time
from typing import Any, Iterator

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .collision import CARRIED_GAP_M, CollisionChecker, Cloud, one_per_cell
from .config import BenchConfig, apply
from .grasp import GraspCandidate, Proposals
from .kinematics import PAD_Z_M, PiperKinematics
from .motion import CORNER_RAD, corner, rounded, timed
from .perception import BasketAnalysis, BoardSight, DetectedObject, ScenePerception

LINE_STEP_M = 0.010          # 直线段每隔多远解一次 IK
RETREAT_M, MIN_RETREAT_M = 0.080, 0.045
LIFT_M, MIN_LIFT_M = 0.120, 0.060
JOINT_JUMP_RAD = 0.25        # 相邻两步关节变化超过它说明手腕翻转，直线走不了
CARRY_TOP_M = 0.38           # 带着物体时 TCP 最高到哪（再高会靠近俯视相机）
ROOMY_M = 0.008              # 粗筛时比最低要求还多出这么多，细查才基本不会再碰
NEAR_TARGET_M = 0.006        # 移动到物体上方时，离物体本身最少留多少
CORNERS_RAD = (CORNER_RAD, 0.2, 0.1, 0.05)       # 拐角从大到小试，哪个不碰东西用哪个
PACE = (1.65, 3.75)          # 比较哪条路快时用的速度、加速度
LEVEL_DEG = 20.0            # 搬运途中，重力方向在手里最好别转过这么多度：再多物体容易在手指间转动、滑脱
CLEAR = 0.02                 # 手臂挡住的不到这么多，就算不挡相机了
OWN_M = 0.012                # 计划定好以后才看见的点，离物体这么近的，算它自己的


@dataclasses.dataclass
class FailedGrasp:
    """试过但没抓住的抓法。物体被碰动过时，按物体移动量换算后再比较。"""

    tip_left: np.ndarray
    closing: np.ndarray
    approach: np.ndarray
    object_left: np.ndarray

    @classmethod
    def of(cls, plan: "PlannedPickAndPlace") -> "FailedGrasp":
        c = plan.candidate
        return cls(c.tip_left, c.closing.copy(), c.approach.copy(), plan.obj.centroid_left.copy())

    def like(self, c: GraspCandidate, obj: DetectedObject) -> bool:
        moved = obj.centroid_left - self.object_left
        moved[2] = 0.0
        return (
            float(np.linalg.norm(c.tip_left - self.tip_left - moved)) < 0.015
            and abs(float(c.closing @ self.closing)) > 0.94
            and float(c.approach @ self.approach) > 0.94
        )


@dataclasses.dataclass
class PlannedPickAndPlace:
    """全程检查通过的抓放计划（关节角都是模型弧度）。"""

    obj: DetectedObject
    candidate: GraspCandidate
    candidate_index: int
    flip_sign: int
    T_left_link6_grasp: np.ndarray
    open_width_m: float
    drop_xyz_m: np.ndarray
    ik_pos_err_mm: float
    ik_rot_err_deg: float
    min_obs_clearance_mm: float
    go: list[np.ndarray]                # 出发的位置 → … → 预抓位
    go_corners: list[float]             # 中间每个点的拐角磨多圆
    approach_path: list[np.ndarray]     # 直线：预抓位 → 抓取点（不含起点）
    lift_path: list[np.ndarray]         # 直线：抓取点 → 抬起（不含起点）
    carry: list[np.ndarray]             # 抬起以后 → … → 篮子上方 → 松手
    carry_corners: list[float]          # 第一个是抬起的终点那个拐角
    inside_basket: float                # 松手时物体有多少比例在篮口范围内
    basket: tuple[np.ndarray, float, float]     # 照片里量到的篮口：中心 xy、半径、篮沿多高（left_base）
    hides: float                        # 停在篮子上方时，手臂挡住了木板上那些东西（连同刚拿走的这个原来的地方）的多大一部分
    home_corner: float = 0.0            # 从松手的地方直接回拍照位时，在篮子上方那个拐角磨多圆
    surroundings: np.ndarray | None = None      # 周围的东西和物体本身（left_base），中途要退回去时现找路用

    @property
    def pregrasp(self) -> np.ndarray:
        return self.go[-1]

    @property
    def drop(self) -> np.ndarray:
        return self.carry[-1]

    @property
    def above_basket(self) -> np.ndarray:
        return self.carry[-2]

    @property
    def way_to_basket(self) -> list[np.ndarray]:
        """从抓取点一直到松手的折线。抬起的直线后半段并成一段，好在那里开始转弯。"""
        return _lift_and_carry(self.approach_path[-1], self.lift_path, self.carry)

    @property
    def way_corners(self) -> list[float]:
        n = len(self.way_to_basket) - len(self.carry) - 2
        return [0.02] * n + self.carry_corners

    @property
    def segments(self) -> list[tuple[str, np.ndarray, float]]:
        """(名字, 路径, 手指张开多大)，画图和检查用。"""
        w = float(self.candidate.width_m)
        return [
            ("到物体上方", rounded(self.go, self.go_corners), self.open_width_m),
            ("伸下去", rounded([self.pregrasp, *self.approach_path], 0.02), self.open_width_m),
            ("抬起、搬到篮子", rounded(self.way_to_basket, self.way_corners), w),
            ("离开篮子", rounded([self.drop, self.above_basket]), 0.095),
        ]

    def moving_seconds(self, speed: float, accel: float) -> float:
        """手臂一路不停要走多久。"""
        return sum(timed(path, speed, accel).seconds for _, path, _ in self.segments)

    def to_summary(self) -> dict[str, Any]:
        c = self.candidate
        points = {"start": self.go[0], "pregrasp": self.pregrasp, "grasp": self.approach_path[-1], "lift": self.lift_path[-1], "above_basket": self.above_basket, "drop": self.drop}
        return {
            "object_label": self.obj.label,
            "object_centroid_left_m": [round(float(x), 4) for x in self.obj.centroid_left],
            "object_height_mm": round(self.obj.height_m * 1000.0, 1),
            "grasp_source": c.source,
            "grasp_score": round(float(c.score), 4),
            "grasp_rank": self.candidate_index + 1,
            "grasp_tip_left_m": [round(float(x), 4) for x in c.tip_left],
            "grasp_approach": [round(float(x), 3) for x in c.approach],
            "grasp_closing": [round(float(x), 3) for x in c.closing],
            "grasp_width_mm": round(float(c.width_m) * 1000.0, 1),
            "open_width_mm": round(self.open_width_m * 1000.0, 1),
            "drop_xyz_left_m": [round(float(x), 4) for x in self.drop_xyz_m],
            "inside_basket": round(self.inside_basket, 2),
            "ik_pos_err_mm": round(self.ik_pos_err_mm, 3),
            "ik_rot_err_deg": round(self.ik_rot_err_deg, 3),
            "min_obs_clearance_mm": round(self.min_obs_clearance_mm, 1),
            "hides_board": round(self.hides, 3),
            "waypoints_deg": {k: [round(float(np.rad2deg(v)), 2) for v in q] for k, q in points.items()},
        }


def _lift_and_carry(q_grasp: np.ndarray, lift: list[np.ndarray], carry: list[np.ndarray]) -> list[np.ndarray]:
    keep = min(len(lift) - 1, int(np.ceil(MIN_LIFT_M / LINE_STEP_M)))
    return [q_grasp, *lift[:keep], lift[-1], *carry]


def _camera_up_link6(tcp_xyz: np.ndarray, yaw_rad: float, down_pitch_rad: float, tcp_z: float = PAD_Z_M) -> np.ndarray:
    """腕部相机朝上（link6 -X 朝上）的 link6 位姿，用于中转点和篮子上方。"""
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    u, v = np.cos(down_pitch_rad), np.sin(down_pitch_rad)
    T = np.eye(4)
    T[:3, :3] = np.array([[-v * c, -s, u * c], [-v * s, c, u * s], [-u, 0.0, -v]])
    T[:3, 3] = np.asarray(tcp_xyz, dtype=np.float64) - tcp_z * T[:3, 2]
    return T


def _thin(pts: np.ndarray, cell: float, limit: int) -> np.ndarray:
    out = pts[np.sort(one_per_cell(pts, cell))]
    return out if len(out) <= limit else out[np.linspace(0, len(out) - 1, limit).astype(int)]


def _on_top(cfg: BenchConfig, obstacles: np.ndarray, body: np.ndarray, cell: float = 0.005) -> np.ndarray:
    """障碍点里压在物体上面的那些。物体边上 5 mm 以内的不算：挨着的东西，边缘的深度本来就分不太清。"""
    b, o = (apply(cfg.T_board_left, p) for p in (body, obstacles))
    if not len(b) or not len(o):
        return obstacles[:0]
    lo = b[:, :2].min(0) - 2 * cell
    ij, io = (np.floor((p[:, :2] - lo) / cell).astype(int) for p in (b, o))
    top = np.zeros(ij.max(0) + 3, dtype=np.float32)
    np.maximum.at(top, tuple(ij.T), b[:, 2].astype(np.float32))
    inner = cv2.erode(cv2.morphologyEx((top > 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), np.ones((3, 3), np.uint8)) > 0
    near = np.all((io >= 0) & (io < top.shape), axis=1)
    out = np.zeros(len(o), dtype=bool)
    i, j = io[near].T
    out[near] = inner[i, j] & (o[near, 2] > top[i, j] + 0.005)
    return obstacles[out]



def buried(cfg: BenchConfig, obstacles: np.ndarray, body: np.ndarray) -> bool:
    """上面压着别的东西：不管怎么抓，竖直抬起来都会顶到它，得先把上面的拿走。"""
    rise = np.arange(3, int(round(MIN_LIFT_M / LINE_STEP_M)) + 1) * LINE_STEP_M          # 前 2 厘米刚离开，挨着的不算；同 plan() 里抬起那一段
    p, top = _thin(body, 0.010, 260) + rise[:, None, None] * cfg.T_left_board[:3, 2], _on_top(cfg, obstacles, body)
    return len(top) >= 10 and float(cKDTree(top).query(p.reshape(-1, 3), distance_upper_bound=CARRIED_GAP_M)[0].min()) < CARRIED_GAP_M - 0.001


def _turn_z(rad: np.ndarray) -> np.ndarray:
    """绕竖直方向转 rad（任意形状的数组）的旋转矩阵 (..., 3, 3)。"""
    c, s, o, i = np.cos(rad), np.sin(rad), np.zeros_like(rad), np.ones_like(rad)
    return np.stack([c, -s, o, s, c, o, o, o, i], axis=-1).reshape(*np.shape(rad), 3, 3)


def _turn_y(rad: np.ndarray) -> np.ndarray:
    c, s, o, i = np.cos(rad), np.sin(rad), np.zeros_like(rad), np.ones_like(rad)
    return np.stack([c, o, s, o, i, o, -s, o, c], axis=-1).reshape(*np.shape(rad), 3, 3)


def _turn_cost(deg: np.ndarray) -> np.ndarray:
    """重力方向在手里转过这么多度的代价。"""
    return np.asarray(deg) / 60.0 + np.maximum(0.0, np.asarray(deg) - LEVEL_DEG) / 20.0


def _near_mask(xy: np.ndarray, reach_m: float, cell: float = 0.004):
    """返回一个函数：给定 (..., 2) 的点，判断离 xy 点集是否不到 reach_m（查表，比逐点求距离快得多）。"""
    lo = xy.min(0) - reach_m - cell
    shape = np.ceil((xy.max(0) - lo + reach_m) / cell).astype(int) + 2
    grid = np.stack(np.meshgrid(*(np.arange(n) for n in shape), indexing="ij"), -1) * cell + lo
    near = cKDTree(xy).query(grid.reshape(-1, 2), distance_upper_bound=reach_m)[0].reshape(shape) < reach_m

    def look(p: np.ndarray) -> np.ndarray:
        ij = np.round((p - lo) / cell).astype(int)
        ok = np.all((ij >= 0) & (ij < shape), axis=-1)
        ij = np.where(ok[..., None], ij, 0)
        return ok & near[ij[..., 0], ij[..., 1]]

    return look


class PickToBasketPlanner:
    def __init__(self, cfg: BenchConfig, kin: PiperKinematics, checker: CollisionChecker) -> None:
        self.cfg = cfg
        self.kin = kin
        self.checker = checker

    # ------------------------------------------------------------------ 小工具
    def _line(self, T: np.ndarray, q0: np.ndarray, direction: np.ndarray, dist: float) -> list[np.ndarray]:
        """从位姿 T（关节角 q0）沿直线平移，逐点解 IK；手腕要翻转或够不到时停在那里。返回走到的各点（不含起点）。"""
        path, q = [], q0
        n = int(np.ceil(dist / LINE_STEP_M))
        for k in range(1, n + 1):
            Tk = T.copy()
            Tk[:3, 3] += direction * (dist * k / n)
            r = self.kin.solve_link6(Tk, q_ref=q, pos_tol_m=0.002, rot_tol_rad=0.02)
            if r is None or float(np.abs(r[0] - q).max()) > JOINT_JUMP_RAD:
                break
            q = r[0]
            path.append(q)
        return path

    def _clear_prefix(self, path: list[np.ndarray], opening: float, cloud: Cloud, *, carried=None, free_until: int = 0, **what: Any) -> tuple[int, float, str]:
        """沿路径逐点检查，返回 (能走到第几个点, 离障碍最近多少, 停下的原因)。前 free_until 个点不检查夹着的物体（刚离开板面）。what 同 check_states。"""
        if not path:
            return 0, 999.0, ""
        worst = 999.0
        for lo, hi, body in ((0, min(free_until, len(path)), None), (min(free_until, len(path)), len(path), carried)):
            if hi > lo:
                n, gap, why = self.checker.check_path(np.array(path[lo:hi]), opening, cloud=cloud, carried=body, **what)
                worst = min(worst, gap)
                if why:
                    return lo + n, worst, why.split("(")[0]
        return len(path), worst, ""

    def _round_corner(self, a: np.ndarray, b: np.ndarray, c: np.ndarray, opening: float, **what: Any) -> tuple[float, float]:
        """a → b → c 在 b 处最多能磨多圆，返回 (拐角大小；磨不了时为 0, 离障碍最近多少)。"""
        for size in CORNERS_RAD:
            arc = corner(a, b, c, size)[::4]
            if not len(arc):
                return size, 999.0
            _, gap, why = self.checker.check_path(arc, opening, **what)
            if not why:
                return size, gap
        return 0.0, 999.0

    def _smooth(self, points: list[np.ndarray], opening: float, step_rad: float = 0.05, **what: Any) -> tuple[list[float] | None, float]:
        """折线走不走得通；走得通时，每个拐角找出能磨到多圆。返回 (每个中间点的拐角大小；走不通时为 None, 离障碍最近多少)。"""
        line = [points[0][None]]
        for a, b in zip(points[:-1], points[1:]):
            n = max(1, int(np.ceil(float(np.abs(b - a).max()) / step_rad)))
            line.append(a + (b - a) * (np.arange(1, n + 1)[:, None] / n))
        _, worst, why = self.checker.check_path(np.concatenate(line), opening, **what)
        if why:
            return None, worst
        corners = []
        for a, b, c in zip(points[:-2], points[1:-1], points[2:]):
            size, gap = self._round_corner(a, b, c, opening, **what)
            corners.append(size)
            worst = min(worst, gap)
        return corners, worst

    def _transit_poses(self, obj: DetectedObject, q_ref: np.ndarray) -> list[np.ndarray]:
        """木板上方的中转姿态：先到物体上空，再往下走。"""
        xy = obj.centroid_left[:2]
        yaw = float(np.arctan2(xy[1], xy[0]))
        z = max(0.29, float(obj.bbox_max_left[2]) + 0.14)
        out = []
        for pitch, dz in ((48.0, 0.0), (70.0, 0.0), (48.0, 0.05), (30.0, 0.03)):
            r = self.kin.solve_link6(_camera_up_link6(np.array([*xy, z + dz]), yaw, np.radians(pitch)), q_ref=q_ref, pos_tol_m=0.01, rot_tol_rad=0.25)
            if r is not None:
                out.append(r[0])
        return out

    # ------------------------------------------------------------------ 放进篮子
    def _drop_poses(self, basket: BasketAnalysis, q_lift: np.ndarray, hull: np.ndarray) -> tuple[np.ndarray, ...] | None:
        """在整个篮口里搜投放姿态，返回按代价从小到大排好的 (篮子上方的关节角, 松手的关节角, 物体在篮口里的比例, 松手时 TCP 的位置, 代价, 其中歪了多少度的代价)。

        hull: 夹着的物体（link6 坐标系）。首选保持抓取时的姿态、只绕竖直方向转过去：重力方向在手里不变，物体不容易转动、滑脱。
        手腕够不到时让夹爪往外斜一些；再不行才用手腕相机朝上、斜着伸进篮子的姿态。
        """
        centre, radius = basket.center_xy_m, basket.radius_m
        T_lift = self.kin.fk_link6(q_lift)
        R0, com, tcp = T_lift[:3, :3], hull.mean(0), np.array([0.0, 0.0, PAD_Z_M])
        here = R0 @ com + T_lift[:3, 3]

        # 落点：篮口里 2.5 cm 一格，物体重心离篮口边至少 4.5 cm
        g = np.arange(-radius, radius, 0.025)
        spots = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        spots = centre + spots[np.linalg.norm(spots, axis=1) < radius - 0.045]
        az = np.arctan2(spots[:, 1], spots[:, 0])
        yaw, lean = np.radians([0, 20, -20, 45, -45, 75, -75, 110, -110]), np.radians([0, 15, 30, 45, 60, -15])
        tilt = _turn_z(az)[:, None] @ _turn_y(-lean)[None] @ _turn_z(-np.arctan2(here[1], here[0]))      # (S, 倾斜, 3, 3)
        kept = (tilt[:, None] @ _turn_z(yaw)[None, :, None]) @ R0
        up = np.array([[[_camera_up_link6(np.zeros(3), a + w, p)[:3, :3] for p in np.radians([55, 42, 68, 80, 30])] for w in np.radians([0, 20, -20, 40, -40])] for a in az])
        S = len(spots)
        R = np.concatenate([kept.reshape(S, -1, 3, 3), up.reshape(S, -1, 3, 3)], axis=1)
        n_kept = len(yaw) * len(lean)
        swing = np.degrees(np.arccos(np.clip(np.einsum("sko,o->sk", R[:, :, 2], R0[2]), -1.0, 1.0)))        # 重力方向在手里转过的角度
        turn = _turn_cost(swing)
        cost = turn + np.where(np.arange(R.shape[1]) >= n_kept, 0.1, 0.0)

        body = np.einsum("skij,mj->skmi", R, hull - com)
        xy = body[..., :2] + spots[:, None, None]
        inside = (np.linalg.norm(xy - centre, axis=-1) < radius - 0.01).mean(-1)
        cost = cost + 3.0 * (1.0 - inside) + 2.0 * np.maximum(0.0, np.linalg.norm(spots - centre, axis=1) - (radius - 0.07))[:, None]
        handle = basket.handle_points_left
        if len(handle) >= 20:
            cost = cost + 1.5 * _near_mask(handle[:, :2], 0.010)(xy).mean(-1)
        bottom = body[..., 2].min(-1)                      # 物体最低点相对重心的高度

        poses = []
        for level, extra in ((0.02, 0.0), (-0.05, 0.05), (0.06, 0.08), (0.10, 0.16)):       # 松手时物体最低点比篮沿高多少
            pair = []
            for z in (max(level + 0.025, 0.040), level):
                T = np.tile(np.eye(4), (*R.shape[:2], 1, 1))
                T[..., :3, :3] = R
                T[..., :3, 3] = np.concatenate([np.broadcast_to(spots[:, None], (*R.shape[:2], 2)), (basket.rim_z_m + z - bottom)[..., None]], axis=-1) - np.einsum("skij,j->ski", R, com)
                pair.append(T.reshape(-1, 4, 4))
            poses.append((*pair, (cost + extra).reshape(-1), inside.reshape(-1), turn.reshape(-1)))
        T_high, T_drop, cost, inside, turn = (np.concatenate(v) for v in zip(*poses))
        at = np.einsum("nij,j->ni", T_drop[:, :3, :3], tcp) + T_drop[:, :3, 3]
        ok = np.einsum("nj,j->n", T_high[:, 2, :3], tcp) + T_high[:, 2, 3] < CARRY_TOP_M
        T_high, T_drop, cost, inside, at, turn = T_high[ok], T_drop[ok], cost[ok], inside[ok], at[ok], turn[ok]

        ref = np.tile(q_lift, (len(T_high), 1))
        ref[:, 0] += np.arctan2(T_high[:, 1, 3], T_high[:, 0, 3]) - np.arctan2(T_lift[1, 3], T_lift[0, 3])
        hi, ok1 = self.kin.ik_batch(T_high, ref)
        lo, ok2 = self.kin.ik_batch(T_drop, hi)
        ok = ok1 & ok2 & (np.abs(lo - hi).max(1) < 0.6)
        if not ok.any():
            return None
        cost = cost[ok] + 0.20 * np.abs(hi[ok] - q_lift).max(1)
        k = np.argsort(cost, kind="stable")
        return hi[ok][k], lo[ok][k], inside[ok][k], at[ok][k], cost[k], turn[ok][k]

    def _turned(self, a: np.ndarray, b: np.ndarray, level: np.ndarray, n: int = 10) -> np.ndarray:
        """从 a 直接走到 b（关节角，(N, 6)，a 可以只有一个），途中重力方向在手里最多转过多少度。level: 抓着物体时重力在手里的方向。"""
        s = np.linspace(0.0, 1.0, n + 1)[1:, None]
        q = np.broadcast_to(a, b.shape)[:, None] + (b - a)[:, None] * s
        down = self.kin.fk_batch(q.reshape(-1, 6))["link6"][:, 2, :3]
        return np.degrees(np.arccos(np.clip(down @ level, -1.0, 1.0))).reshape(len(b), -1).max(1)

    def _halfway(self, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
        """q0 到每个 q1 (N, 6) 的中途：位置绕着底座转过一半，手的姿态也正好转过一半，这样途中手不会翻得比两头还歪。解不出来的是 NaN。"""
        T0, T1 = self.kin.fk_link6(q0), self.kin.fk_batch(q1)["link6"]
        a0, a1 = np.arctan2(T0[1, 3], T0[0, 3]), np.arctan2(T1[:, 1, 3], T1[:, 0, 3])
        r, a = (np.hypot(T0[0, 3], T0[1, 3]) + np.hypot(T1[:, 0, 3], T1[:, 1, 3])) / 2.0, (a0 + a1) / 2.0
        T = np.tile(np.eye(4), (len(q1), 1, 1))
        half = Rotation.from_rotvec(Rotation.from_matrix(np.einsum("ji,njk->nik", T0[:3, :3], T1[:, :3, :3])).as_rotvec() / 2.0).as_matrix()
        T[:, :3, :3] = np.einsum("ij,njk->nik", T0[:3, :3], half)
        T[:, :3, 3] = np.stack([r * np.cos(a), r * np.sin(a), np.maximum(T0[2, 3], T1[:, 2, 3])], axis=1)
        q, ok = self.kin.ik_batch(T, (q0 + q1) / 2.0)
        return np.where(ok[:, None], q, np.nan)

    def _basket_route(self, scene: ScenePerception, q_home: np.ndarray, q_grasp: np.ndarray, lift: list[np.ndarray], vias: list[np.ndarray], opening: float,
                      carried: np.ndarray, cloud: Cloud, sight: BoardSight, stats: collections.Counter, limit: int = 8) -> dict[str, Any] | None:
        """从抬起的位置到篮子：先成批粗筛，再按代价从小到大细查全程，返回第一个走得通的。"""
        q_lift, hull = lift[-1], _thin(carried, 0.018, 90)
        found = self._drop_poses(scene.basket, q_lift, hull)
        if found is None:
            stats["basket_ik"] += 1
            return None
        hi, lo, inside, at, cost, turn = found
        open_m, quick = float(self.cfg.safety["gripper_open_m"]), self.checker.quick_batch
        keep, spare = [], []
        for i in range(0, min(len(hi), 6000), 200):
            idx = np.arange(i, min(i + 200, len(hi)))
            room = np.full(len(idx), np.inf)
            for q, width, body in ((lo, opening, hull), (hi, opening, hull), (lo, open_m, None)):
                on = room >= 0.0
                room[on] = np.minimum(room[on], quick(q[idx[on]], width, cloud, carried=body))
            keep += idx[room >= 0.0].tolist()
            spare += room[room >= 0.0].tolist()
            if sum(v >= ROOMY_M for v in spare) >= 30:
                break
        if not keep:
            stats["basket_blocked"] += 1
            return None

        def room_on_way(q0: np.ndarray, targets: np.ndarray, width: float, body: np.ndarray | None, n: int = 14) -> np.ndarray:
            a = np.linspace(0.0, 1.0, n + 1)[1:-1, None]
            Q = np.broadcast_to(q0, targets.shape)[:, None] + (targets - q0)[:, None] * a
            return quick(Q.reshape(-1, 6), width, cloud, carried=body).reshape(len(targets), -1).min(1)

        keep, near = np.array(keep), np.array(spare)
        first = np.argsort(np.where(near >= ROOMY_M, 0.0, 1.0) + cost[keep], kind="stable")[:120]
        # 停在篮子上方时最好别挡住剩下的东西：松手时看一眼就能接着抓，要重新认也不用转开
        hides = np.zeros(len(hi))
        hides[keep[first]] = sight.hidden(hi[keep[first]], open_m)
        cost = cost + 1.5 * np.maximum(0.0, hides - CLEAR)
        # 每个松手姿态有几种走法：直接过去、中途把手摆正、从物体上方绕过去。各走法途中歪了多少，都算进代价里
        ends, level = hi[keep[first]], self.kin.fk_link6(q_lift)[2, :3]
        half = self._halfway(q_lift, ends)
        some = np.isfinite(half[:, 0])
        ways: list[tuple[float, np.ndarray | None, np.ndarray]] = [(0.0, None, self._turned(q_lift, ends, level))]
        if some.any():
            over = np.full(len(ends), 180.0)
            over[some] = np.maximum(self._turned(q_lift, half[some], level), self._turned(half[some], ends[some], level))
            ways.append((0.10, half, over))
        for v in vias:
            if room_on_way(q_lift, v[None], opening, hull)[0] >= 0.0:
                ways.append((0.15, np.tile(v, (len(ends), 1)), np.maximum(self._turned(q_lift, v[None], level)[0], self._turned(v, ends, level))))
        whole = cost[keep[first]] - turn[keep[first]]
        rank = np.stack([whole + extra + _turn_cost(deg) for extra, _, deg in ways])                 # (走法, 松手姿态)
        by = np.argsort(np.where(near[first] >= ROOMY_M, 0.0, 1.0) + rank.min(0), kind="stable")
        tight: list[tuple[float, int, int]] = []

        def walk(j: int, way: int) -> dict[str, Any] | None:
            """细查一条完整的路：抬起 → 篮子上方 → 松手 → 退出 → 需要时能回到拍照位。"""
            k, via = int(keep[first[j]]), ways[way][1]
            q_hi, q_lo = hi[k], lo[k]
            carry = [*([] if via is None else [via[j]]), q_hi, q_lo]
            corners, gap = self._smooth([q_lift, *carry], opening, cloud=cloud, carried=carried)
            if corners is not None:
                back, gap_b = self._smooth([q_lo, q_hi, q_home], open_m, cloud=cloud)
                if back is not None:
                    # 抬起的终点也尽量磨圆，不行就在那里停一下
                    turn, gap_t = self._round_corner(_lift_and_carry(q_grasp, lift, carry)[-len(carry) - 2], q_lift, carry[0], opening, cloud=cloud, carried=carried)
                    return {"carry": carry, "corners": [turn, *corners], "home_corner": back[0], "xyz": at[k], "gap": min(gap, gap_b, gap_t), "inside": float(inside[k]), "hides": float(hides[k])}
            stats["basket_detail"] += 1
            return None

        # 分批粗查，代价小的先来；宽裕的路马上细查，窄的留到最后
        for part in (by[i : i + 20] for i in range(0, len(by), 20)):
            home = np.minimum(near[first[part]], room_on_way(q_home, ends[part], open_m, None))
            part = part[home >= 0.0]
            if not len(part):
                continue
            room = np.full((len(ways), len(part)), -1.0)
            for i, (_, via, _) in enumerate(ways):
                on = np.arange(len(part)) if via is None else np.flatnonzero(np.isfinite(via[part, 0]))
                if len(on):
                    room[i, on] = np.minimum(home[home >= 0.0][on], room_on_way(q_lift if via is None else via[part[on]], ends[part[on]], opening, hull))
                    if via is not None and i == 1 and some.any():
                        room[i, on] = np.minimum(room[i, on], room_on_way(q_lift, via[part[on]], opening, hull))
            price = rank[:, part] + 10.0 * np.maximum(0.0, 0.015 - room)
            for n in np.argsort(price, axis=None):
                i, j = np.unravel_index(int(n), price.shape)
                if room[i, j] < 0.0:
                    continue
                if room[i, j] < ROOMY_M:
                    tight.append((float(price[i, j]), int(part[j]), int(i)))
                    continue
                if limit <= 0:
                    return None
                limit -= 1
                found_way = walk(int(part[j]), int(i))
                if found_way:
                    return found_way
        for _, j, i in sorted(tight)[:limit]:
            found_way = walk(j, i)
            if found_way:
                return found_way
        stats["basket_way"] += 1
        return None

    def still_free(self, plan: PlannedPickAndPlace, points: np.ndarray) -> bool:
        """计划定好以后又看见了这些点（left_base）：照着走一遍，会不会碰到它们。"""
        if not len(points):
            return True
        cloud, held, T = Cloud(points), plan.obj.points_left, plan.T_left_link6_grasp
        for path, width in ((plan.approach_path, plan.open_width_m), (plan.lift_path, float(plan.candidate.width_m))):
            if not self.checker.check_states(np.array(path), width, cloud=cloud, tight=True)[0].all():
                return False
        go, carry = rounded(plan.go, plan.go_corners)[::4], rounded([plan.lift_path[-1], *plan.carry], [0.0] * (len(plan.carry) - 1))[::4]
        if self.checker.quick_batch(go, plan.open_width_m, cloud).min() < 0.0 or self.checker.quick_batch(carry, float(plan.candidate.width_m), cloud).min() < 0.0:
            return False
        apart = points[cKDTree(held).query(points, distance_upper_bound=OWN_M)[0] > OWN_M]          # 离它很近的，多半是它自己露出来的另一块
        body = (_thin(held, 0.010, 200) - T[:3, 3]) @ T[:3, :3]
        way = np.concatenate([np.array(plan.lift_path), carry])
        return not len(apart) or bool(self.checker.quick_batch(way, float(plan.candidate.width_m), Cloud(apart), carried=body).min() >= 0.0)

    # ------------------------------------------------------------------ 从任意位置回去
    def way_home(self, q: np.ndarray, opening: float, q_home: np.ndarray, obstacles: np.ndarray) -> list[np.ndarray] | None:
        """急停之后从任意姿态回停靠位，返回途经的关节角（最后一个是 q_home），没有安全路线返回 None。

        先直着往上提，提到能直接转回去的高度再走；上不去就先沿手指伸出的反方向退出来，再往上。
        急停时手可能正贴着东西，起步这一段只要求不比现在更近。obstacles: 现场点云，已去掉手臂本身和手边的东西（可能还夹在手里）。
        """
        up = self.cfg.T_left_board[:3, 2]
        obstacles = _thin(obstacles, 0.007, 40000)
        cloud = Cloud(obstacles)
        gap = self.checker.check_state(q, opening, cloud=cloud, min_obs_gap=-1.0)[1]
        near = float(np.clip(gap - 0.003, 0.0, float(self.cfg.safety["min_obstacle_clearance_m"])))
        T = self.kin.fk_link6(q)
        back = self._line(T, q, -T[:3, 2], RETREAT_M)
        back = back[: self._clear_prefix(back, opening, cloud, min_obs_gap=near)[0]]
        climbs = []
        for first in ([], back):
            start = first[-1] if first else q
            T = self.kin.fk_link6(start)
            height = float(self.cfg.height_above_board((T[:3, :3] @ [0.0, 0.0, PAD_Z_M] + T[:3, 3])[None])[0])
            rise = self._line(T, start, up, 0.34 - height) if height < 0.33 else []
            rise = rise[: self._clear_prefix(rise, opening, cloud, min_obs_gap=near)[0]]
            climbs.append(([start, *rise], first, [k for k in range(len(rise) + 1) if height + k * LINE_STEP_M >= 0.16]))
        # 太低的时候不横着走；手臂伸得太远、提不到那么高时，才从能提到的最高点走
        for points, first, ks in (*climbs, *((p, f, [len(p) - 1]) for p, f, high in climbs if not high)):
            if not ks:
                continue
            from_q = np.array([points[k] for k in ks])
            a = np.linspace(0.0, 1.0, 26)[1:-1, None]
            way = from_q[:, None] + (q_home - from_q)[:, None] * a
            room = self.checker.quick_batch(way.reshape(-1, 6), opening, cloud).reshape(len(ks), -1).min(1)
            for j in sorted(np.flatnonzero(room >= 0.0), key=lambda j: (room[j] < ROOMY_M, ks[j]))[:6]:
                if self.checker.check_segment(from_q[j], q_home, opening, step_rad=0.04, cloud=cloud)[0]:
                    return [*first, *points[1 : ks[j] + 1], q_home.copy()]
        return None

    # ------------------------------------------------------------------ 主流程
    def _reachable(self, candidates: list[GraspCandidate], order: list[int], refs: list[np.ndarray], cloud: Cloud, stats: collections.Counter) -> Iterator[tuple]:
        """按顺序给出手能放到位、又不碰东西的抓法：(第几个候选, 手腕朝哪边, link6 位姿, 关节角, 位置误差, 角度误差, 张开多大)。

        成批检查。同一个抓法有几种手腕角度时，离 refs[0] 近的先来（路短）。
        """
        open_max = float(self.cfg.safety["gripper_open_m"])
        todo = [(rank, i, flip) for rank, i in enumerate(order) for flip in candidates[i].flips]
        for k in range(0, len(todo), 12):
            found = []
            for rank, i, flip in todo[k : k + 12]:
                stats["tested"] += 1
                c, seen = candidates[i], []
                T = c.link6_pose(flip)
                for ref in refs:
                    g = self.kin.solve_link6(T, q_ref=ref, pos_tol_m=0.001, rot_tol_rad=0.01)
                    if g is not None and not any(np.abs(g[0] - q).max() < 0.05 for q in seen):
                        seen.append(g[0])
                        opening = min(open_max, c.open_width_m if c.open_width_m else c.width_m + 0.030)
                        found.append((rank, float(np.abs(g[0] - refs[0]).max()), i, flip, T, *g, opening))
                if not seen:
                    stats["out_of_reach"] += 1
            if not found:
                continue
            found.sort(key=lambda f: f[:2])
            ok, _, why = self.checker.check_states(np.array([f[5] for f in found]), np.array([f[8] for f in found]), cloud=cloud, tight=True)
            for f, fine, text in zip(found, ok, why):
                if fine:
                    yield f[2:]
                else:
                    stats["grasp_" + text.split("(")[0]] += 1

    def _go(self, start: list[np.ndarray], q_pre: np.ndarray, vias: list[np.ndarray], opening: float, cloud: Cloud, body: Cloud) -> tuple[list[np.ndarray], list[float], float] | None:
        """从 start 到预抓位：直接过去，或者经过物体上方，哪条快先查哪条。start 可以有几个点，前面的都要经过。"""
        ways = [[*start, *via, q_pre] for via in ([], *([v] for v in vias))]
        ways.sort(key=lambda w: timed(rounded(w), *PACE).seconds)
        open_max = float(self.cfg.safety["gripper_open_m"])
        for gap_obs, gap_body in ((None, NEAR_TARGET_M + 0.004), (NEAR_TARGET_M + 0.004, NEAR_TARGET_M)):      # 先按平时的余量，都不行再放宽
            for way in ways:
                corners, gap = self._smooth(way, opening, cloud=cloud, min_obs_gap=gap_obs, target=body, target_gap=gap_body)
                if corners is None:
                    continue
                # 出发时手指可能还张得更开
                if opening < open_max - 0.002 and self.checker.check_path(rounded(way, corners)[:60:5], open_max, cloud=cloud, min_obs_gap=gap_obs)[2]:
                    continue
                return way, corners, gap
        return None

    def plan(
        self,
        scene: ScenePerception,
        proposals: Proposals,
        start: np.ndarray | list[np.ndarray],
        *,
        home: np.ndarray | None = None,
        avoid: list[FailedGrasp] | None = None,
        time_limit_s: float = 30.0,
    ) -> tuple[PlannedPickAndPlace | None, dict[str, int]]:
        """返回 (计划, 各种原因被淘汰的次数)。

        start: 从哪出发（给几个点时，会依次经过）。home: 放完以后要能从篮子上方回到的位置，不给就是出发的位置。
        avoid: 已经试过没抓住的抓法，类似的排到后面。
        """
        obj = scene.selected
        stats: collections.Counter = collections.Counter()
        if obj is None:
            return None, {"no_object": 1}
        if not scene.basket.found:
            return None, {"no_basket": 1}
        start = [np.asarray(q, dtype=np.float64) for q in (start if isinstance(start, list) else [start])]
        q_home = start[-1] if home is None else home
        t_end = time.monotonic() + time_limit_s
        candidates, body = proposals.candidates, proposals.body_left
        cloud, target, on_top = Cloud(scene.obstacle_points_left), Cloud(body), Cloud(_on_top(self.cfg, scene.obstacle_points_left, body))
        up = self.cfg.T_left_board[:3, 2]
        hull = _thin(body, 0.010, 260)
        vias = self._transit_poses(obj, start[-1])
        sight = BoardSight(self.cfg, self.checker, scene.views_board["cam_high"], [o.mask_high for o in scene.objects])

        def order(i: int) -> float:
            c = candidates[i]
            return max(c.worth, 0.02) * (0.35 if any(f.like(c, obj) for f in avoid or ()) else 1.0)

        ranked = sorted(range(len(candidates)), key=order, reverse=True)
        for i, flip, T, q_grasp, pe, re, opening in self._reachable(candidates, ranked, [start[-1], *vias[:1]], cloud, stats):
            if time.monotonic() > t_end:
                stats["time_out"] += 1
                break
            cand = candidates[i]
            # 直线退出（反过来就是伸下去的路）
            back = self._line(T, q_grasp, -T[:3, 2], RETREAT_M)
            n, gap_a, why = self._clear_prefix(back, opening, cloud, tight=True)
            back = back[:n]
            if len(back) * LINE_STEP_M < MIN_RETREAT_M - 1e-6:
                stats["approach_" + (why or "out_of_reach")] += 1
                continue
            q_pre = back[-1]

            # 竖直抬起：不会撞到挨在旁边的东西，只怕上面压着东西
            carried = (hull - T[:3, 3]) @ T[:3, :3]
            above = self._line(T, q_grasp, up, LIFT_M + 0.08)
            n, gap_l, why = self._clear_prefix(above, cand.width_m, cloud, carried=carried, free_until=2, carried_cloud=on_top, tight=True)
            # 抬到哪里开始转弯：平时抬 12 cm；旁边有更高的东西就抬到它上面，抬不了那么高就在够得着的地方转
            first = int(round(MIN_LIFT_M / LINE_STEP_M)) - 1
            free = np.zeros(0, dtype=bool)
            if n > first:
                free = self.checker.check_states(np.array(above[first:n]), cand.width_m, cloud=cloud, carried=carried)[0]
            if not free.any():
                stats["lift_" + (why or ("no_room_to_turn" if n > first else "out_of_reach"))] += 1
                continue
            ends, usual = first + np.flatnonzero(free), int(round(LIFT_M / LINE_STEP_M)) - 1
            lift = above[: int(ends[ends >= usual].min() if (ends >= usual).any() else ends.max()) + 1]

            # 出发的位置 → 预抓位：一路不碰障碍，也不碰要抓的物体
            over = self._line(T, q_pre, up, 0.05)
            route = self._go(start, q_pre, [*over[-1:], *above[min(len(above), 18) - 1 :][:1], *vias], opening, cloud, target)
            if route is None:
                stats["transit_blocked"] += 1
                continue

            drop = self._basket_route(scene, q_home, q_grasp, lift, vias, cand.width_m, carried, cloud, sight, stats)
            if drop is None:
                stats["basket_fail"] += 1
                continue
            worst = min(gap_a, gap_l, route[2], drop["gap"])
            return PlannedPickAndPlace(
                obj=obj, candidate=cand, candidate_index=i, flip_sign=flip, T_left_link6_grasp=T, open_width_m=opening, drop_xyz_m=drop["xyz"],
                ik_pos_err_mm=pe * 1000.0, ik_rot_err_deg=float(np.degrees(re)), min_obs_clearance_mm=worst * 1000.0 if worst < 900 else 999.0,
                go=route[0], go_corners=route[1], approach_path=[*reversed(back[:-1]), q_grasp], lift_path=lift, carry=drop["carry"], carry_corners=drop["corners"],
                inside_basket=drop["inside"], basket=(scene.basket.center_xy_m, scene.basket.radius_m, scene.basket.rim_z_m), hides=drop["hides"], home_corner=drop["home_corner"],
            ), dict(stats)
        return None, dict(stats)


def explain_failure(stats: dict[str, int]) -> str:
    """规划失败时给人看的一句话原因：看哪一关淘汰得最多。"""
    if stats.get("no_basket"):
        return "照片里没看清竹篮的篮口，不知道往哪放"
    groups = {
        "手臂够不到这个位置": ("out_of_reach", "approach_out_of_reach", "lift_out_of_reach", "approach_joint_limit", "lift_joint_limit", "grasp_joint_limit"),
        "物体周围太挤，手指或手腕会碰到旁边的东西": ("grasp_finger_obs_collision", "grasp_obs_collision", "approach_finger_obs_collision", "approach_obs_collision", "transit_blocked"),
        "手会碰到木板": ("grasp_finger_board", "grasp_body_board", "grasp_table_collision"),
        "抬起来会碰到旁边的东西": ("lift_obs_collision", "lift_finger_obs_collision", "lift_carry_obs_gap", "lift_carry_floor_gap", "lift_carry_self_gap", "lift_carry_box_gap"),
        "放不进竹篮（会碰到提手或篮沿）": ("basket_fail",),
    }
    count = {text: sum(stats.get(k, 0) for k in keys) for text, keys in groups.items()}
    text = max(count, key=count.get)
    return text if count[text] else "没有走得通的路线"

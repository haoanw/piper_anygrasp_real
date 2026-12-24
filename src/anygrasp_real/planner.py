"""抓起木板上的物体、越过竹篮提手放进右边竹篮：按打分从高到低逐个试抓法，返回第一个全程走得通的。

全程 = 从当前姿态到物体上方 → 直线伸下去 → 直线抬起 → 带着物体到篮子上方 → 下降松手 → 撤离回到出发的位置。
全程从 q_start 出发、最后回到 q_start（拍照位或停靠位）。每一段都按手臂真实外形、夹着的物体的真实形状，对照固定障碍和实时点云检查。
"""

from __future__ import annotations

import collections
import dataclasses
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .collision import CollisionChecker, DistanceField
from .config import BenchConfig, apply
from .grasp import GraspCandidate, Proposals
from .kinematics import PAD_Z_M, PiperKinematics
from .perception import BasketAnalysis, DetectedObject, ScenePerception

LINE_STEP_M = 0.010          # 直线段每隔多远解一次 IK
RETREAT_M, MIN_RETREAT_M = 0.080, 0.045
LIFT_M, MIN_LIFT_M = 0.120, 0.060
JOINT_JUMP_RAD = 0.25        # 相邻两步关节变化超过它说明手腕翻转，直线走不了
CARRY_TOP_M = 0.38           # 带着物体时 TCP 最高到哪（再高会靠近俯视相机）
ROOMY_M = 0.008              # 粗筛时比最低要求还多出这么多，细查才基本不会再碰
NEAR_TARGET_M = 0.006        # 移动到物体上方时，离物体本身最少留多少
FIELD_BOX = ([-0.15, -0.62, -0.06], [0.55, 0.36, 0.56])     # 粗筛用的障碍距离格子覆盖的范围（left_base）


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
    waypoints: dict[str, np.ndarray]    # start, transit_pick, pregrasp, grasp, lift, above_basket, drop, retreat_basket, home
    approach_path: list[np.ndarray]     # 直线：pregrasp → grasp（不含起点）
    lift_path: list[np.ndarray]         # 直线：grasp → lift（不含起点）
    carry_via: list[np.ndarray]         # lift → above_basket 之间的中转点（可以为空）
    inside_basket: float                # 松手时物体有多少比例在篮口范围内

    @property
    def segments(self) -> list[tuple[str, str, str, float]]:
        w = float(self.candidate.width_m)
        return [
            ("1_transit_to_board", "start", "transit_pick", self.open_width_m),
            ("2_move_to_pregrasp", "transit_pick", "pregrasp", self.open_width_m),
            ("3_approach_grasp", "pregrasp", "grasp", self.open_width_m),
            ("4_lift_object", "grasp", "lift", w),
            ("5_carry_above_basket", "lift", "above_basket", w),
            ("6_lower_to_drop", "above_basket", "drop", w),
            ("7_retreat_from_basket", "drop", "retreat_basket", 0.095),
            ("8_return_home", "retreat_basket", "home", 0.095),
        ]

    def to_summary(self) -> dict[str, Any]:
        c = self.candidate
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
            "waypoints_deg": {k: [round(float(np.rad2deg(v)), 2) for v in q] for k, q in self.waypoints.items()},
        }


def _camera_up_link6(tcp_xyz: np.ndarray, yaw_rad: float, down_pitch_rad: float, tcp_z: float = PAD_Z_M) -> np.ndarray:
    """腕部相机朝上（link6 -X 朝上）的 link6 位姿，用于中转点和篮子上方。"""
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    u, v = np.cos(down_pitch_rad), np.sin(down_pitch_rad)
    T = np.eye(4)
    T[:3, :3] = np.array([[-v * c, -s, u * c], [-v * s, c, u * s], [-u, 0.0, -v]])
    T[:3, 3] = np.asarray(tcp_xyz, dtype=np.float64) - tcp_z * T[:3, 2]
    return T


def _thin(pts: np.ndarray, cell: float, limit: int) -> np.ndarray:
    _, first = np.unique(np.floor(pts / cell).astype(np.int32), axis=0, return_index=True)
    out = pts[np.sort(first)]
    return out if len(out) <= limit else out[np.linspace(0, len(out) - 1, limit).astype(int)]


def _turn_z(rad: np.ndarray) -> np.ndarray:
    """绕竖直方向转 rad（任意形状的数组）的旋转矩阵 (..., 3, 3)。"""
    c, s, o, i = np.cos(rad), np.sin(rad), np.zeros_like(rad), np.ones_like(rad)
    return np.stack([c, -s, o, s, c, o, o, o, i], axis=-1).reshape(*np.shape(rad), 3, 3)


def _turn_y(rad: np.ndarray) -> np.ndarray:
    c, s, o, i = np.cos(rad), np.sin(rad), np.zeros_like(rad), np.ones_like(rad)
    return np.stack([c, o, s, o, i, o, -s, o, c], axis=-1).reshape(*np.shape(rad), 3, 3)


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

    def _clear_prefix(
        self, q0: np.ndarray, path: list[np.ndarray], opening: float, tree, *, carried=None, free_until: int = 0, min_gap: float | None = None
    ) -> tuple[int, float, str]:
        """沿路径逐点检查，返回 (能走到第几个点, 最小间隙, 停下的原因)。free_until 之前的点不检查夹着的物体（刚离开板面）。"""
        worst, why = 999.0, ""
        for i, q in enumerate(path):
            ok, gaps, why = self.checker.check_state(q, opening, obs_tree=tree, min_obs_gap=min_gap, carried=carried if i + 1 > free_until else None)
            if not ok:
                return i, worst, why.split("(")[0]
            worst = min(worst, gaps.get("obs_gap", 999.0))
        return len(path), worst, ""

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
        """在整个篮口里搜投放姿态，返回按代价从小到大排好的 (篮子上方的关节角, 松手的关节角, 物体在篮口里的比例, 松手时 TCP 的位置, 代价)。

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
        cost = swing / 60.0 + np.where(np.arange(R.shape[1]) >= n_kept, 0.1, 0.0)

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
            poses.append((*pair, (cost + extra).reshape(-1), inside.reshape(-1)))
        T_high, T_drop, cost, inside = (np.concatenate(v) for v in zip(*poses))
        at = np.einsum("nij,j->ni", T_drop[:, :3, :3], tcp) + T_drop[:, :3, 3]
        ok = np.einsum("nj,j->n", T_high[:, 2, :3], tcp) + T_high[:, 2, 3] < CARRY_TOP_M
        T_high, T_drop, cost, inside, at = T_high[ok], T_drop[ok], cost[ok], inside[ok], at[ok]

        ref = np.tile(q_lift, (len(T_high), 1))
        ref[:, 0] += np.arctan2(T_high[:, 1, 3], T_high[:, 0, 3]) - np.arctan2(T_lift[1, 3], T_lift[0, 3])
        hi, ok1 = self.kin.ik_batch(T_high, ref)
        lo, ok2 = self.kin.ik_batch(T_drop, hi)
        ok = ok1 & ok2 & (np.abs(lo - hi).max(1) < 0.6)
        if not ok.any():
            return None
        cost = cost[ok] + 0.10 * np.abs(hi[ok] - q_lift).max(1)
        k = np.argsort(cost, kind="stable")
        return hi[ok][k], lo[ok][k], inside[ok][k], at[ok][k], cost[k]

    def _basket_route(self, scene: ScenePerception, q_home: np.ndarray, q_lift: np.ndarray, vias: list[np.ndarray], opening: float,
                      carried: np.ndarray, tree, field: DistanceField, stats: collections.Counter, limit: int = 8) -> dict[str, Any] | None:
        """从抬起的位置到篮子：先成批粗筛，再按代价从小到大细查全程，返回第一个走得通的。"""
        hull = _thin(carried, 0.018, 90)
        found = self._drop_poses(scene.basket, q_lift, hull)
        if found is None:
            stats["basket_ik"] += 1
            return None
        hi, lo, inside, at, cost = found
        open_m, quick = float(self.cfg.safety["gripper_open_m"]), self.checker.quick_batch
        keep, spare = [], []
        for i in range(0, min(len(hi), 6000), 500):
            idx = np.arange(i, min(i + 500, len(hi)))
            room = np.full(len(idx), np.inf)
            for q, width, body in ((lo, opening, hull), (hi, opening, hull), (lo, open_m, None)):
                on = room >= 0.0
                room[on] = np.minimum(room[on], quick(q[idx[on]], width, field, carried=body))
            keep += idx[room >= 0.0].tolist()
            spare += room[room >= 0.0].tolist()
            if sum(v >= ROOMY_M for v in spare) >= 60:
                break
        if not keep:
            stats["basket_blocked"] += 1
            return None

        def room_on_way(q0: np.ndarray, targets: np.ndarray, width: float, body: np.ndarray | None, n: int = 24) -> np.ndarray:
            a = np.linspace(0.0, 1.0, n + 1)[1:-1, None]
            Q = q0 + (targets - q0)[:, None] * a
            return quick(Q.reshape(-1, 6), width, field, carried=body).reshape(len(targets), -1).min(1)

        keep, near = np.array(keep), np.array(spare)
        first = np.argsort(np.where(near >= ROOMY_M, 0.0, 1.0) + cost[keep], kind="stable")[:120]
        ways = [[], *([v] for v in vias if room_on_way(q_lift, v[None], opening, hull)[0] >= 0.0)]
        tight: list[tuple[float, int, list[np.ndarray]]] = []

        def walk(k: int, via: list[np.ndarray]) -> dict[str, Any] | None:
            """细查一条完整的路：抬起 → 篮子上方 → 松手 → 退出 → 回到出发的位置。"""
            q_hi, q_lo, worst = hi[k], lo[k], 999.0
            for q0, q1, w, step, body in (
                *((a, b, opening, 0.05, carried) for a, b in zip([q_lift, *via], [*via, q_hi])),
                (q_hi, q_lo, opening, 0.035, carried), (q_lo, q_hi, open_m, 0.035, None), (q_hi, q_home, open_m, 0.05, None),
            ):
                ok, _, gap = self.checker.check_segment(q0, q1, w, step_rad=step, obs_tree=tree, carried=body)
                worst = min(worst, gap)
                if not ok:
                    stats["basket_detail"] += 1
                    return None
            return {"high": q_hi, "drop": q_lo, "via": via, "xyz": at[k], "gap": worst, "inside": float(inside[k])}

        # 分批粗查，代价小的先来；宽裕的路马上细查，窄的留到最后
        for part in (first[i : i + 20] for i in range(0, len(first), 20)):
            idx = keep[part]
            home = np.minimum(near[part], room_on_way(q_home, hi[idx], open_m, None))
            for via in ways:
                on = np.flatnonzero(home >= 0.0)
                if not len(on):
                    break
                room = np.minimum(home[on], room_on_way(via[-1] if via else q_lift, hi[idx[on]], opening, hull))
                rank = cost[idx[on]] + 10.0 * np.maximum(0.0, 0.015 - room)
                tight += [(float(rank[j]), int(idx[on[j]]), via) for j in np.flatnonzero((room >= 0.0) & (room < ROOMY_M))]
                for j in np.argsort(rank)[: len(on)]:
                    if room[j] < ROOMY_M:
                        continue
                    if limit <= 0:
                        return None
                    limit -= 1
                    found_way = walk(int(idx[on[j]]), via)
                    if found_way:
                        return found_way
        for _, k, via in sorted(tight, key=lambda t: t[0])[:limit]:
            found_way = walk(k, via)
            if found_way:
                return found_way
        stats["basket_way"] += 1
        return None

    # ------------------------------------------------------------------ 从任意位置回去
    def way_home(self, q: np.ndarray, opening: float, q_home: np.ndarray, obstacles: np.ndarray) -> list[np.ndarray] | None:
        """急停之后从任意姿态回停靠位，返回途经的关节角（最后一个是 q_home），没有安全路线返回 None。

        先直着往上提，提到能直接转回去的高度再走；上不去就先沿手指伸出的反方向退出来，再往上。
        急停时手可能正贴着东西，起步这一段只要求不比现在更近。obstacles: 现场点云，已去掉手臂本身和手边的东西（可能还夹在手里）。
        """
        up = self.cfg.T_left_board[:3, 2]
        obstacles = _thin(obstacles, 0.007, 40000)
        tree, field = (cKDTree(obstacles) if len(obstacles) >= 10 else None), DistanceField(obstacles, *FIELD_BOX)
        gap = self.checker.check_state(q, opening, obs_tree=tree, min_obs_gap=-1.0)[1].get("obs_gap", 1.0)
        near = float(np.clip(gap - 0.003, 0.0, float(self.cfg.safety["min_obstacle_clearance_m"])))
        T = self.kin.fk_link6(q)
        back = self._line(T, q, -T[:3, 2], RETREAT_M)
        back = back[: self._clear_prefix(q, back, opening, tree, min_gap=near)[0]]
        climbs = []
        for first in ([], back):
            start = first[-1] if first else q
            T = self.kin.fk_link6(start)
            height = float(self.cfg.height_above_board((T[:3, :3] @ [0.0, 0.0, PAD_Z_M] + T[:3, 3])[None])[0])
            rise = self._line(T, start, up, 0.34 - height) if height < 0.33 else []
            rise = rise[: self._clear_prefix(start, rise, opening, tree, min_gap=near)[0]]
            climbs.append(([start, *rise], first, [k for k in range(len(rise) + 1) if height + k * LINE_STEP_M >= 0.16]))
        # 太低的时候不横着走；手臂伸得太远、提不到那么高时，才从能提到的最高点走
        for points, first, ks in (*climbs, *((p, f, [len(p) - 1]) for p, f, high in climbs if not high)):
            if not ks:
                continue
            from_q = np.array([points[k] for k in ks])
            a = np.linspace(0.0, 1.0, 26)[1:-1, None]
            way = from_q[:, None] + (q_home - from_q)[:, None] * a
            room = self.checker.quick_batch(way.reshape(-1, 6), opening, field).reshape(len(ks), -1).min(1)
            for j in sorted(np.flatnonzero(room >= 0.0), key=lambda j: (room[j] < ROOMY_M, ks[j]))[:6]:
                if self.checker.check_segment(from_q[j], q_home, opening, step_rad=0.04, obs_tree=tree)[0]:
                    return [*first, *points[1 : ks[j] + 1], q_home.copy()]
        return None

    # ------------------------------------------------------------------ 主流程
    def plan(
        self,
        scene: ScenePerception,
        proposals: Proposals,
        q_start: np.ndarray,
        opening_start: float,
        *,
        avoid: list[FailedGrasp] | None = None,
        time_limit_s: float = 30.0,
    ) -> tuple[PlannedPickAndPlace | None, dict[str, int]]:
        """返回 (计划, 各种原因被淘汰的次数)。avoid: 已经试过没抓住的抓法，类似的排到后面。"""
        obj = scene.selected
        stats: collections.Counter = collections.Counter()
        if obj is None:
            return None, {"no_object": 1}
        if not scene.basket.found:
            return None, {"no_basket": 1}
        t_end = time.monotonic() + time_limit_s
        candidates, body = proposals.candidates, proposals.body_left
        obstacles = scene.obstacle_points_left
        tree = cKDTree(obstacles) if len(obstacles) >= 10 else None
        with_target = cKDTree(np.vstack([obstacles, body]))
        open_max = float(self.cfg.safety["gripper_open_m"])
        up = self.cfg.T_left_board[:3, 2]
        hull = _thin(body, 0.010, 260)
        field = DistanceField(obstacles, *FIELD_BOX)
        vias = self._transit_poses(obj, q_start)

        def order(i: int) -> float:
            c = candidates[i]
            return c.score * (0.35 if any(f.like(c, obj) for f in avoid or ()) else 1.0)

        for i in sorted(range(len(candidates)), key=order, reverse=True):
            cand = candidates[i]
            opening = min(open_max, cand.open_width_m if cand.open_width_m else cand.width_m + 0.030)
            for flip in cand.flips:
                if time.monotonic() > t_end:
                    stats["time_out"] += 1
                    return None, dict(stats)
                stats["tested"] += 1
                T = cand.link6_pose(flip)
                g = self.kin.solve_link6(T, q_ref=vias[0] if vias else q_start, pos_tol_m=0.001, rot_tol_rad=0.01)
                if g is None:
                    stats["out_of_reach"] += 1
                    continue
                q_grasp, pe, re = g
                ok, gaps, why = self.checker.check_state(q_grasp, opening, obs_tree=tree)
                if not ok:
                    stats["grasp_" + why.split("(")[0]] += 1
                    continue

                # 直线退出（反过来就是伸下去的路）
                back = self._line(T, q_grasp, -T[:3, 2], RETREAT_M)
                n, gap_a, why = self._clear_prefix(q_grasp, back, opening, tree)
                back = back[:n]
                if len(back) * LINE_STEP_M < MIN_RETREAT_M - 1e-6:
                    stats["approach_" + (why or "out_of_reach")] += 1
                    continue
                q_pre = back[-1]

                # 直线抬起：前 2 cm 物体刚离开板面，不拿它和周围比
                carried = (hull - T[:3, 3]) @ T[:3, :3]
                lift = self._line(T, q_grasp, up, LIFT_M)
                n, gap_l, why = self._clear_prefix(q_grasp, lift, cand.width_m, tree, carried=carried, free_until=2)
                lift = lift[:n]
                if len(lift) * LINE_STEP_M < MIN_LIFT_M - 1e-6:
                    stats["lift_" + (why or "out_of_reach")] += 1
                    continue

                # 起点 → 物体上方 → 预抓：一路不碰障碍，也不碰要抓的物体
                route = None
                above = self._line(T, q_grasp, up, LIFT_M + 0.06)
                for via in ([v] for v in (*vias, *above[-1:])):
                    ok, _, g1 = self.checker.check_segment(q_start, via[0], opening, step_rad=0.05, obs_tree=with_target, min_obs_gap=NEAR_TARGET_M + 0.004)
                    if ok:
                        ok, _, g2 = self.checker.check_segment(via[0], q_pre, opening, step_rad=0.05, obs_tree=with_target, min_obs_gap=NEAR_TARGET_M)
                    if ok:
                        route = (via[0], min(g1, g2))
                        break
                if route is None:
                    ok, _, g1 = self.checker.check_segment(q_start, q_pre, opening, step_rad=0.05, obs_tree=with_target, min_obs_gap=NEAR_TARGET_M)
                    if not ok:
                        stats["transit_blocked"] += 1
                        continue
                    route = (q_pre.copy(), g1)

                drop = self._basket_route(scene, q_start, lift[-1], vias, cand.width_m, carried, tree, field, stats)
                if drop is None:
                    stats["basket_fail"] += 1
                    continue

                worst = min(gap_a, gap_l, route[1], drop["gap"], gaps.get("obs_gap", 999.0))
                points = {
                    "start": q_start.copy(), "transit_pick": route[0], "pregrasp": q_pre, "grasp": q_grasp, "lift": lift[-1],
                    "above_basket": drop["high"], "drop": drop["drop"], "retreat_basket": drop["high"].copy(), "home": q_start.copy(),
                }
                return (
                    PlannedPickAndPlace(
                        obj=obj, candidate=cand, candidate_index=i, flip_sign=flip, T_left_link6_grasp=T, open_width_m=opening,
                        drop_xyz_m=drop["xyz"], ik_pos_err_mm=pe * 1000.0, ik_rot_err_deg=float(np.degrees(re)),
                        min_obs_clearance_mm=worst * 1000.0 if worst < 900 else 999.0, waypoints=points,
                        approach_path=[*reversed(back[:-1]), q_grasp], lift_path=lift, carry_via=drop["via"], inside_basket=drop["inside"],
                    ),
                    dict(stats),
                )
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

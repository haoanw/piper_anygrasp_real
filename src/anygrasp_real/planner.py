"""PiPER 左臂 6-DoF 任意抓取 + 避开竹篮提手投放的完整碰撞感知运动规划器。"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .collision import CollisionChecker
from .config import BenchConfig
from .grasp import GraspCandidate
from .kinematics import PAD_Z_M, TCP_Z_M, TIP_Z_M, PiperKinematics
from .perception import BasketAnalysis, DetectedObject, ScenePerception


@dataclasses.dataclass
class PlannedPickAndPlace:
    """经过运动学 + 全链路碰撞检测验证的完整抓放计划（全部关节角为模型弧度）。"""

    obj: DetectedObject
    candidate: GraspCandidate
    candidate_index: int
    flip_sign: int
    T_left_link6_grasp: np.ndarray
    open_width_m: float
    close_target_m: float
    drop_xyz_m: np.ndarray
    ik_pos_err_mm: float
    ik_rot_err_deg: float
    min_obs_clearance_mm: float
    waypoints: dict[str, np.ndarray]  # 关键节点：start, transit_pick, pregrasp, grasp, lift, above_basket, drop, retreat_basket, park
    segments: list[tuple[str, str, str, float]]  # (phase_name, from_key, to_key, opening_m)
    approach_path: list[np.ndarray] = dataclasses.field(default_factory=list)  # 笛卡尔直线接近路径 pregrasp -> grasp
    lift_path: list[np.ndarray] = dataclasses.field(default_factory=list)      # 笛卡尔直线抬升路径 grasp -> lift

    def to_summary(self) -> dict[str, Any]:
        return {
            "object_label": self.obj.label,
            "object_centroid_left_m": [round(float(x), 4) for x in self.obj.centroid_left],
            "object_height_mm": round(self.obj.height_m * 1000.0, 1),
            "grasp_source": self.candidate.source,
            "grasp_score": round(float(self.candidate.score), 4),
            "grasp_center_left_m": [round(float(x), 4) for x in self.candidate.center_left],
            "grasp_width_mm": round(float(self.candidate.width_m) * 1000.0, 1),
            "open_width_mm": round(self.open_width_m * 1000.0, 1),
            "close_target_mm": round(self.close_target_m * 1000.0, 1),
            "drop_xyz_left_m": [round(float(x), 4) for x in self.drop_xyz_m],
            "ik_pos_err_mm": round(self.ik_pos_err_mm, 3),
            "ik_rot_err_deg": round(self.ik_rot_err_deg, 3),
            "min_obs_clearance_mm": round(self.min_obs_clearance_mm, 1),
            "waypoints_deg": {
                k: [round(float(np.rad2deg(v)), 2) for v in q] for k, q in self.waypoints.items()
            },
        }


def grasp_to_link6(
    candidate: GraspCandidate,
    board_z: float,
    flip_sign: int = 1,
    pitch_about_close_rad: float = 0.0,
) -> np.ndarray | None:
    """将统一抓取候选（X=开合轴, Z=接近轴）映射到 PiPER link6 坐标系（Y=开合轴, Z=接近轴, -X=腕部相机）。
    支持绕开合轴微调接近仰角（保持完全相同的双指接触点与抓宽，解决 PiPER J5 ±70° 腕部限位）。
    """
    z_app = np.asarray(candidate.T_left_grasp[:3, 2], dtype=np.float64)
    nz = np.linalg.norm(z_app)
    if nz < 1e-6:
        return None
    z_app /= nz

    x_close = np.asarray(candidate.T_left_grasp[:3, 0], dtype=np.float64)
    x_close = x_close - np.dot(x_close, z_app) * z_app
    nc = np.linalg.norm(x_close)
    if nc < 1e-6:
        return None
    x_close /= nc

    if abs(pitch_about_close_rad) > 1e-6:
        # 绕 x_close 轴旋转 z_app（罗德里格斯公式）：不改变接触中心与开合方向
        ca, sa = np.cos(pitch_about_close_rad), np.sin(pitch_about_close_rad)
        z_app = z_app * ca + np.cross(x_close, z_app) * sa
        z_app /= np.linalg.norm(z_app)
        if z_app[2] > 0.15:
            return None

    y_l6 = float(flip_sign) * x_close
    z_l6 = z_app
    x_l6 = np.cross(y_l6, z_l6)
    x_l6 /= np.linalg.norm(x_l6)
    R_l6 = np.column_stack([x_l6, y_l6, z_l6])

    center = np.asarray(candidate.center_left, dtype=np.float64).copy()
    p_l6 = center - TCP_Z_M * z_l6

    # 保护木板表面：确保指尖不戳进木板（留 >= 3mm 余量）
    p_tip = p_l6 + TIP_Z_M * z_l6
    min_tip_z = board_z + 0.003
    if p_tip[2] < min_tip_z:
        dz = min_tip_z - p_tip[2]
        if dz > 0.022:
            return None
        p_l6[2] += dz

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_l6
    T[:3, 3] = p_l6
    return T


def _camera_up_link6(tcp_xyz: np.ndarray, yaw_rad: float, down_pitch_rad: float, tcp_z: float = PAD_Z_M) -> np.ndarray:
    """构造腕部相机朝上（link6 -X 朝上）的 link6 位姿，适用于中转点与篮子投放点。"""
    c, s = np.cos(yaw_rad), np.sin(yaw_rad)
    u, v = np.cos(down_pitch_rad), np.sin(down_pitch_rad)
    # 与 cup_service/arm.py grasp_rotation 同构：z 朝前下，-x 朝上
    R = np.array(
        [
            [-v * c, -s, u * c],
            [-v * s, c, u * s],
            [-u, 0.0, -v],
        ],
        dtype=np.float64,
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(tcp_xyz, dtype=np.float64) - tcp_z * R[:, 2]
    return T


class PickToBasketPlanner:
    """规划从黄色木板抓起任意物体并避开提手投放到右边竹篮的完整无碰撞轨迹。"""

    def __init__(self, cfg: BenchConfig, kin: PiperKinematics, checker: CollisionChecker) -> None:
        self.cfg = cfg
        self.kin = kin
        self.checker = checker

    def _plan_basket_drop(
        self,
        basket: BasketAnalysis,
        q_from: np.ndarray,
        opening_carry: float,
        carried_r: float,
        obs_tree: cKDTree | None,
        hanging_below_m: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
        """规划 (q_above_basket, q_drop, q_retreat, drop_xyz, min_obs_gap)。"""
        # 优先使用感知推荐的投放 XY，其次遍历其余候选点
        xy_list = [basket.drop_xy_m] + [
            np.asarray(item["xy"], dtype=np.float64) for item in basket.candidate_scores[1:]
        ]
        if not xy_list:
            xy_list = [np.asarray(self.cfg.basket["center_xy_m"], dtype=np.float64)]

        best: tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None
        for xy in xy_list[:4]:
            base_yaw = float(np.arctan2(xy[1], xy[0]))
            # 按从低到高的投放高度搜索（既尽量靠近篮内，又绝对不碰提手/篮沿）
            z_trials = np.arange(basket.drop_z_m, max(basket.drop_z_m, basket.transit_z_m) + 0.01, 0.025)
            z_high = min(0.37, max(basket.transit_z_m, basket.handle_max_z_m + 0.055 + hanging_below_m, float(z_trials[-1]) + 0.04))

            for z_drop in z_trials:
                for dyaw_deg in (0.0, 20.0, -20.0, 40.0, -40.0):
                    for pitch_deg in (55.0, 42.0, 68.0, 30.0):
                        yaw = base_yaw + np.deg2rad(dyaw_deg)
                        pitch = np.deg2rad(pitch_deg)
                        T_high = _camera_up_link6(np.array([xy[0], xy[1], z_high]), yaw, pitch)
                        T_drop = _camera_up_link6(np.array([xy[0], xy[1], z_drop]), yaw, pitch)

                        r_high = self.kin.solve_link6(T_high, q_ref=q_from, pos_tol_m=0.005, rot_tol_rad=0.12)
                        if r_high is None:
                            continue
                        q_high = r_high[0]
                        ok_h, _, _ = self.checker.check_state(
                            q_high, opening_carry, obs_tree=obs_tree, carried_radius_m=carried_r
                        )
                        if not ok_h:
                            continue

                        r_drop = self.kin.solve_link6(T_drop, q_ref=q_high, pos_tol_m=0.005, rot_tol_rad=0.12)
                        if r_drop is None:
                            continue
                        q_drop = r_drop[0]
                        ok_d, _, _ = self.checker.check_state(
                            q_drop, opening_carry, obs_tree=obs_tree, carried_radius_m=carried_r
                        )
                        if not ok_d:
                            continue

                        # 检查整段 q_from -> q_high -> q_drop -> q_high(张开夹爪撤回)
                        ok1, _, g1 = self.checker.check_segment(
                            q_from, q_high, opening_carry, step_rad=0.055, obs_tree=obs_tree, carried_radius_m=carried_r
                        )
                        if not ok1:
                            continue
                        ok2, _, g2 = self.checker.check_segment(
                            q_high, q_drop, opening_carry, obs_tree=obs_tree, carried_radius_m=carried_r
                        )
                        if not ok2:
                            continue
                        open_m = float(self.cfg.safety["gripper_open_m"])
                        ok3, _, g3 = self.checker.check_segment(
                            q_drop, q_high, open_m, obs_tree=obs_tree, carried_radius_m=0.0
                        )
                        if not ok3:
                            continue

                        min_g = min(g1, g2, g3)
                        # 评分：安全间隙大 + 投放高度低（落差小）+ 关节余量大
                        score = min(min_g, 0.08) * 10.0 - z_drop * 1.5 + self.kin.clearance(q_drop)
                        if best is None or score > best[0]:
                            best = (score, q_high, q_drop, q_high.copy(), np.array([xy[0], xy[1], z_drop]), min_g)
                        if min_g >= 0.035 and self.kin.clearance(q_drop) >= 0.10:
                            break
                    if best is not None and best[5] >= 0.035:
                        break
                if best is not None:
                    break
            if best is not None:
                break

        if best is None:
            return None
        _, q_high, q_drop, q_retreat, drop_xyz, min_g = best
        return q_high, q_drop, q_retreat, drop_xyz, min_g

    def plan(
        self,
        scene: ScenePerception,
        candidates: list[GraspCandidate],
        q_start: np.ndarray,
        opening_start: float,
    ) -> tuple[PlannedPickAndPlace | None, dict[str, int]]:
        """遍历排序后的抓取候选，返回首个通过全链路 IK 与碰撞验证的完整抓放计划。"""
        obj = scene.selected
        if obj is None:
            return None, {"no_object": 1}

        board_z = float(self.cfg.board["surface_z_m"])
        open_max = float(self.cfg.safety["gripper_open_m"])
        pregrasp_retreat = float(self.cfg.safety["pregrasp_retreat_m"])
        lift_dz = float(self.cfg.safety["lift_dz_m"])
        close_margin = float(self.cfg.safety["gripper_close_margin_m"])
        q_park = self.cfg.left_arm.park.copy()

        obs_tree = cKDTree(scene.obstacle_points_left) if len(scene.obstacle_points_left) >= 10 else None
        carried_r = float(np.clip(obj.radius_xy_m * 0.65, 0.015, 0.045))

        stats: dict[str, int] = {
            "tested": 0,
            "pose_reject": 0,
            "ik_grasp_fail": 0,
            "col_grasp_fail": 0,
            "ik_pregrasp_fail": 0,
            "col_pregrasp_fail": 0,
            "ik_lift_fail": 0,
            "basket_plan_fail": 0,
            "transit_fail": 0,
        }

        # 高抬安全中转点（位于木板正上方，确保从 park 进出或回 park 不蹭物体/立柱）
        obj_xy = obj.centroid_left[:2]
        yaw_obj = float(np.arctan2(obj_xy[1], obj_xy[0]))
        T_above_board = _camera_up_link6(
            np.array([obj_xy[0], obj_xy[1], max(0.28, obj.bbox_max_left[2] + 0.14)]),
            yaw_obj,
            np.deg2rad(48.0),
        )
        r_tb = self.kin.solve_link6(T_above_board, q_ref=q_start, pos_tol_m=0.010, rot_tol_rad=0.25)
        q_transit_pick_default = r_tb[0] if r_tb is not None else q_park.copy()

        # 优先测试 Contact-GraspNet 中接近方向顺手（从左臂指向物体、不过度反向倒仰）的高分候选，再测试几何兜底
        to_obj = obj.centroid_left[:2] / max(float(np.linalg.norm(obj.centroid_left[:2])), 1e-6)
        is_tall = obj.height_m >= 0.095
        def _cand_key(c: GraspCandidate) -> tuple[int, float]:
            is_cgn = 0 if c.source.startswith("contact_graspnet") else 1
            z_app = c.T_left_grasp[:3, 2]
            fwd = float(z_app[0] * to_obj[0] + z_app[1] * to_obj[1])
            vert = float(-z_app[2])  # 1.0 = 纯垂直从上往下抓，0.0 = 水平铲
            w_bonus = 0.06 if c.width_m >= 0.020 else -0.08
            if is_tall:
                # 高物体（水瓶/饮料盒）：允许自然前倾侧抓
                dir_score = 0.22 * max(-0.3, fwd) + 0.12 * vert
            else:
                # 中低矮/扁平物体：强烈优先垂直顶抓，惩罚斜着平铲！
                back_pen = -0.25 if fwd < -0.35 else 0.0
                dir_score = 0.35 * vert + back_pen
            return (is_cgn, -(float(c.score) + dir_score + w_bonus))

        ordered = sorted(candidates, key=_cand_key)
        for idx, cand in enumerate(ordered):
            # 对 Contact-GraspNet 候选优先试原始姿态（0°），若 J5 超限则绕同一开合轴微调接近仰角（保持完全相同夹持点！）
            pitch_list = (0.0, 20.0, -20.0, 38.0, -38.0) if cand.source.startswith("contact_graspnet") else (0.0,)
            flips = []
            for p_deg in pitch_list:
                p_rad = float(np.deg2rad(p_deg))
                for s in (1, -1):
                    T = grasp_to_link6(cand, board_z=board_z, flip_sign=s, pitch_about_close_rad=p_rad)
                    if T is not None:
                        # 优先小偏角 + 腕部相机朝上（x_l6[2] < 0）
                        flips.append((abs(p_deg) * 0.02 + float(T[2, 0]), s, T))
            if not flips:
                stats["pose_reject"] += 1
                continue
            flips.sort(key=lambda t: t[0])

            open_pick = float(np.clip(max(cand.width_m + 0.038, 0.088 if len(scene.objects) <= 1 else cand.width_m + 0.035), 0.055, open_max))
            close_target = float(np.clip(cand.width_m - close_margin, 0.002, max(0.002, open_pick - 0.012)))
            opening_carry = float(np.clip(cand.width_m, 0.012, open_max))

            for _, flip_sign, T_grasp in flips:
                stats["tested"] += 1

                # 1. 抓取姿态 IK（严格位置 < 2mm、姿态 < 2°）
                res_g = self.kin.solve_link6(T_grasp, q_ref=q_transit_pick_default, pos_tol_m=0.002, rot_tol_rad=0.035)
                if res_g is None:
                    stats["ik_grasp_fail"] += 1
                    continue
                q_grasp, pe_g, re_g = res_g
                ok_g, _, _ = self.checker.check_state(
                    q_grasp, open_pick, obs_tree=obs_tree, check_fingers_against_obs=True
                )
                if not ok_g:
                    stats["col_grasp_fail"] += 1
                    continue

                # 2. 笛卡尔直线预抓路径（从抓取点沿 -Z 逐步后退 8cm，严格禁止手腕 J4/J5/J6 跨奇异翻转！）
                back_steps = 6
                q_prev = q_grasp.copy()
                rev_path = [q_grasp.copy()]
                pre_ok = True
                for k in range(1, back_steps + 1):
                    dist_k = pregrasp_retreat * (k / back_steps)
                    T_k = T_grasp.copy()
                    T_k[:3, 3] = T_grasp[:3, 3] - dist_k * T_grasp[:3, 2]
                    res_k = self.kin.solve_link6(T_k, q_ref=q_prev, pos_tol_m=0.003, rot_tol_rad=0.05)
                    if res_k is None:
                        pre_ok = False
                        break
                    q_k = res_k[0]
                    # 严禁相邻步出现手腕翻转或大关节跳变（防止侧扫撞飞物体！）
                    if float(np.max(np.abs(q_k - q_prev))) > 0.28 or abs(q_k[3] - q_prev[3]) > 0.22 or abs(q_k[5] - q_prev[5]) > 0.22:
                        pre_ok = False
                        break
                    rev_path.append(q_k)
                    q_prev = q_k
                if not pre_ok:
                    stats["ik_pregrasp_fail"] += 1
                    continue
                approach_path = list(reversed(rev_path))  # pregrasp -> ... -> grasp
                q_pregrasp = approach_path[0]
                # 再次校验整段总手腕变化，绝不允许 J4/J6 大角度翻转
                if abs(q_pregrasp[3] - q_grasp[3]) > 0.55 or abs(q_pregrasp[5] - q_grasp[5]) > 0.55:
                    stats["ik_pregrasp_fail"] += 1
                    continue
                g_pre = 999.0
                for qa, qb in zip(approach_path[:-1], approach_path[1:]):
                    ok_seg, _, g_seg = self.checker.check_segment(qa, qb, open_pick, step_rad=0.03, obs_tree=obs_tree)
                    g_pre = min(g_pre, g_seg)
                    if not ok_seg:
                        pre_ok = False
                        break
                if not pre_ok:
                    stats["col_pregrasp_fail"] += 1
                    continue

                # 3. 抓起竖直笛卡尔直线抬升（同样严禁 J4/J6 手腕翻转甩飞物体！）
                target_lift_z = max(T_grasp[2, 3] + lift_dz, scene.basket.transit_z_m - 0.04)
                lift_steps = 5
                q_prev = q_grasp.copy()
                lift_path = []
                lift_ok = True
                for k in range(1, lift_steps + 1):
                    T_lk = T_grasp.copy()
                    T_lk[2, 3] = T_grasp[2, 3] + (target_lift_z - T_grasp[2, 3]) * (k / lift_steps)
                    res_lk = self.kin.solve_link6(T_lk, q_ref=q_prev, pos_tol_m=0.005, rot_tol_rad=0.10)
                    if res_lk is None:
                        res_lk = self.kin.solve_link6(T_lk, q_ref=q_prev, pos_tol_m=0.010, allow_relaxed_rot=True)
                    if res_lk is None:
                        lift_ok = False
                        break
                    q_lk = res_lk[0]
                    if float(np.max(np.abs(q_lk - q_prev))) > 0.35 or abs(q_lk[3] - q_prev[3]) > 0.30 or abs(q_lk[5] - q_prev[5]) > 0.30:
                        lift_ok = False
                        break
                    lift_path.append(q_lk)
                    q_prev = q_lk
                if not lift_ok:
                    stats["ik_lift_fail"] += 1
                    continue
                q_lift = lift_path[-1]
                g_lift = 999.0
                for qa, qb in zip([q_grasp] + lift_path[:-1], lift_path):
                    ok_seg, _, g_seg = self.checker.check_segment(
                        qa, qb, opening_carry, step_rad=0.035, obs_tree=obs_tree, carried_radius_m=0.0
                    )
                    g_lift = min(g_lift, g_seg)
                    if not ok_seg:
                        lift_ok = False
                        break
                if not lift_ok:
                    stats["ik_lift_fail"] += 1
                    continue

                # 4. 起点 -> 中转 -> 预抓 检查
                q_transit_pick = q_transit_pick_default
                ok_t0, _, g_t0 = self.checker.check_segment(q_start, q_transit_pick, opening_start, obs_tree=obs_tree)
                ok_t1, _, g_t1 = self.checker.check_segment(q_transit_pick, q_pregrasp, open_pick, obs_tree=obs_tree)
                if not (ok_t0 and ok_t1):
                    # 若中转点不通，尝试直连 q_start -> q_pregrasp
                    ok_direct, _, g_dir = self.checker.check_segment(q_start, q_pregrasp, open_pick, obs_tree=obs_tree)
                    if not ok_direct:
                        stats["transit_fail"] += 1
                        continue
                    q_transit_pick = q_pregrasp.copy()
                    g_t0 = g_t1 = g_dir

                # 5. 规划飞越竹篮提手并投放到篮内的安全路径
                hanging_below = float(np.clip(cand.center_left[2] - obj.bbox_min_left[2], 0.0, 0.08))
                drop_plan = self._plan_basket_drop(
                    scene.basket, q_lift, opening_carry, carried_r, obs_tree=obs_tree, hanging_below_m=hanging_below
                )
                if drop_plan is None:
                    stats["basket_plan_fail"] += 1
                    continue
                q_above_basket, q_drop, q_retreat_basket, drop_xyz, g_drop = drop_plan

                # 6. 检查撤回 -> 停靠位
                ok_home, _, g_home = self.checker.check_segment(
                    q_retreat_basket, q_park, open_max, obs_tree=obs_tree
                )
                if not ok_home:
                    stats["transit_fail"] += 1
                    continue

                min_obs_m = min(g_pre, g_lift, g_t0, g_t1, g_drop, g_home)
                waypoints = {
                    "start": q_start.copy(),
                    "transit_pick": q_transit_pick,
                    "pregrasp": q_pregrasp,
                    "grasp": q_grasp,
                    "lift": q_lift,
                    "above_basket": q_above_basket,
                    "drop": q_drop,
                    "retreat_basket": q_retreat_basket,
                    "park": q_park,
                }
                segments = [
                    ("1_transit_to_board", "start", "transit_pick", open_pick),
                    ("2_move_to_pregrasp", "transit_pick", "pregrasp", open_pick),
                    ("3_approach_grasp", "pregrasp", "grasp", open_pick),
                    ("4_lift_object", "grasp", "lift", close_target),
                    ("5_carry_above_basket", "lift", "above_basket", close_target),
                    ("6_lower_to_drop", "above_basket", "drop", close_target),
                    ("7_retreat_from_basket", "drop", "retreat_basket", open_max),
                    ("8_return_park", "retreat_basket", "park", open_max),
                ]
                return (
                    PlannedPickAndPlace(
                        obj=obj,
                        candidate=cand,
                        candidate_index=idx,
                        flip_sign=flip_sign,
                        T_left_link6_grasp=T_grasp,
                        open_width_m=open_pick,
                        close_target_m=close_target,
                        drop_xyz_m=drop_xyz,
                        ik_pos_err_mm=pe_g * 1000.0,
                        ik_rot_err_deg=float(np.rad2deg(re_g)),
                        min_obs_clearance_mm=(min_obs_m * 1000.0 if min_obs_m < 900.0 else 999.0),
                        waypoints=waypoints,
                        segments=segments,
                        approach_path=approach_path[1:],
                        lift_path=lift_path,
                    ),
                    stats,
                )

        return None, stats

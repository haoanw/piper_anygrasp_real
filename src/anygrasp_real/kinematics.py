"""PiPER 6-DoF 精确正运动学、解析球腕逆运动学与阻尼最小二乘精细求解（纯 NumPy，零 Pinocchio 依赖）。

所有关节角 q 均为标定后的模型弧度（calibrated model rad），绝不直接混用固件原始角。
URDF 参数完全对齐 models/piper/CobotMagicNoGripper.urdf 与 piper-coffee/coffee/arm/kinematics.py。
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from .config import ArmRig

# 来自 models/piper/CobotMagicNoGripper.urdf 的精确 6 关节固定偏置 (xyz, rpy)，关节绕各自局部 +Z 旋转
URDF_JOINTS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("link1", (0.0, 0.0, 0.123), (0.0, 0.0, 0.0)),
    ("link2", (0.0, 0.0, 0.0), (1.5707963267948966, -0.1358999999, -3.141592653589793)),
    ("link3", (0.28503, 0.0, 0.0), (0.0, 0.0, -1.79389999999)),
    ("link4", (-0.021984, -0.25075, 0.0), (1.5707963267948966, 0.0, 0.0)),
    ("link5", (0.0, 0.0, 0.0), (-1.5707963267948966, 0.0, 0.0)),
    ("link6", (0.0, -0.091, 0.0), (1.5707963267948966, 0.0, 0.0)),
)

# 夹爪几何（在 link6 坐标系下：Z 沿接近方向指向指尖，Y 为平行开合轴，-X 为腕部相机朝向）
TIP_Z_M = 0.143
PAD_Z_M = 0.123  # = TIP_Z_M - 0.020，指垫中心（与 piper-coffee tool_past_fingertips_m = -0.020 一致）
TCP_Z_M = 0.128  # 任意物体抓取偏前端一点，便于抓小/薄件同时避免掌面撞物体


def _rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    """URDF 固定轴 XYZ（即 Rz(y) @ Ry(p) @ Rx(r)）。"""
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _se3(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rpy_matrix(*rpy)
    T[:3, 3] = xyz
    return T


_JOINT_FIXED_T = tuple(_se3(xyz, rpy) for _, xyz, rpy in URDF_JOINTS)
_LINK_NAMES = tuple(name for name, _, _ in URDF_JOINTS)


def _rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def wrap_pi(angle: np.ndarray | float) -> np.ndarray | float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


class PiperKinematics:
    """PiPER 6-DoF 运动学：link1..link6 FK、解析球腕 IK 与 DLS 精细求逆。"""

    def __init__(self, rig: ArmRig) -> None:
        self.rig = rig
        self.lower = rig.plan_lower.copy()
        self.upper = rig.plan_upper.copy()
        self.seeds = [np.asarray(s, dtype=np.float64) for s in rig.ik_seeds_rad]
        self.seeds.insert(0, rig.park.copy())

    def link_poses(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """返回 link1..link6 在 left_base 下的 (4, 4) 位姿矩阵。"""
        q = np.asarray(q, dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        out: dict[str, np.ndarray] = {}
        for name, T_fix, qi in zip(_LINK_NAMES, _JOINT_FIXED_T, q):
            T = T @ T_fix @ _rot_z(float(qi))
            out[name] = T.copy()
        return out

    def fk_link6(self, q: np.ndarray) -> np.ndarray:
        """(6,) -> (4, 4) link6 在 left_base 下的位姿。"""
        q = np.asarray(q, dtype=np.float64)
        T = np.eye(4, dtype=np.float64)
        for T_fix, qi in zip(_JOINT_FIXED_T, q):
            T = T @ T_fix @ _rot_z(float(qi))
        return T

    def fk_tool(self, q: np.ndarray, tcp_z: float = PAD_Z_M) -> np.ndarray:
        """(6,) -> (4, 4) 夹爪 TCP 点在 left_base 下的位姿（轴向与 link6 一致）。"""
        T = self.fk_link6(q)
        T_tool = T.copy()
        T_tool[:3, 3] = T[:3, 3] + tcp_z * T[:3, 2]
        return T_tool

    def fk_coffee_tool(self, q: np.ndarray) -> np.ndarray:
        """与 piper-coffee Kinematics.fk() 完全同定义（含 FINGERTIPS_IN_LINK6 diag(-1,-1,1)）。"""
        T = self.fk_link6(q)
        flip = np.eye(4, dtype=np.float64)
        flip[0, 0] = -1.0
        flip[1, 1] = -1.0
        flip[2, 3] = TIP_Z_M + float(self.rig.tool_past_fingertips_m)
        return T @ flip

    def clearance(self, q: np.ndarray) -> float:
        """离规划限位最近关节的余量（rad）；>= 0 表示在安全规划限位内。"""
        q = np.asarray(q, dtype=np.float64)
        return float(np.min(np.minimum(q - self.lower, self.upper - q)))

    def in_limits(self, q: np.ndarray) -> bool:
        return bool(np.all(np.isfinite(q)) and self.clearance(q) >= -1e-6)

    def analytic_ik_link6(
        self,
        T_link6: np.ndarray,
        *,
        wrist_branches: tuple[int, ...] = (1, -1),
        shoulder: int = 1,
    ) -> list[np.ndarray]:
        """精确解析球腕 IK（改写自 cup_service/arm.py），直接求解给定 link6 位姿的全部可行分支。"""
        pos = np.asarray(T_link6[:3, 3], dtype=np.float64)
        rot = np.asarray(T_link6[:3, :3], dtype=np.float64)
        # link6 原点沿局部 +Z 反向 0.091m 即球腕中心（link4/5 交点）
        wrist_center = pos - 0.091 * rot[:, 2]
        x, y, z = float(wrist_center[0]), float(wrist_center[1]), float(wrist_center[2])
        r = shoulder * np.hypot(x, y)
        z_rel = z - 0.123
        q1 = float(np.arctan2(shoulder * y, shoulder * x))
        a = 0.28503
        b = float(np.hypot(0.021984, 0.25075))
        cb = (r * r + z_rel * z_rel - a * a - b * b) / (2.0 * a * b)
        if abs(cb) > 1.0 + 1e-7:
            return []
        beta = float(np.arccos(np.clip(cb, -1.0, 1.0)))
        q3 = beta - (2.0 * np.pi - 1.79389999999 + float(np.arctan2(-0.25075, -0.021984)))
        q2 = float(
            np.mod(
                np.arctan2(z_rel, -r) - np.arctan2(b * np.sin(beta), a + b * cb) - 0.1358999999 + np.pi / 2.0,
                2.0 * np.pi,
            )
            - np.pi / 2.0
        )
        phi = q2 + 0.1358999999 + q3 - 1.79389999999
        c, s, u, v = np.cos(q1), np.sin(q1), np.cos(phi), np.sin(phi)
        R3 = np.array(
            [
                [-u * c, -s, -v * c],
                [-u * s, c, -v * s],
                [v, 0.0, -u],
            ],
            dtype=np.float64,
        )
        M = R3.T @ rot
        sols: list[np.ndarray] = []
        for sign in wrist_branches:
            sf = float(sign)
            q4 = float(np.arctan2(sf * M[1, 2], sf * M[0, 2]))
            q5 = float(sf * np.arctan2(np.hypot(M[0, 2], M[1, 2]), M[2, 2]))
            q6 = float(np.arctan2(sf * M[2, 1], -sf * M[2, 0]))
            for dq6 in (0.0, 2.0 * np.pi, -2.0 * np.pi):
                q = np.array([q1, q2, q3, q4, q5, q6 + dq6], dtype=np.float64)
                if self.in_limits(q):
                    sols.append(q)
        return sols

    def ik_batch(self, T: np.ndarray, q_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """一次解很多个 link6 位姿 (N, 4, 4)，公式同 analytic_ik_link6。返回 (离 q_ref 最近的解 (N, 6), 有没有解 (N,))。"""
        R, wc = T[:, :3, :3], T[:, :3, 3] - 0.091 * T[:, :3, 2]
        r, z = np.hypot(wc[:, 0], wc[:, 1]), wc[:, 2] - 0.123
        a, b = 0.28503, float(np.hypot(0.021984, 0.25075))
        cb = (r * r + z * z - a * a - b * b) / (2.0 * a * b)
        beta = np.arccos(np.clip(cb, -1.0, 1.0))
        q1 = np.arctan2(wc[:, 1], wc[:, 0])
        q3 = beta - (2.0 * np.pi - 1.79389999999 + np.arctan2(-0.25075, -0.021984))
        q2 = np.mod(np.arctan2(z, -r) - np.arctan2(b * np.sin(beta), a + b * cb) - 0.1358999999 + np.pi / 2.0, 2.0 * np.pi) - np.pi / 2.0
        phi = q2 + 0.1358999999 + q3 - 1.79389999999
        c, s, u, v, o = np.cos(q1), np.sin(q1), np.cos(phi), np.sin(phi), np.zeros_like(q1)
        R3 = np.stack([-u * c, -s, -v * c, -u * s, c, -v * s, v, o, -u], axis=1).reshape(-1, 3, 3)
        M = np.einsum("nji,njk->nik", R3, R)
        best, cost = np.zeros((len(T), 6)), np.full(len(T), np.inf)
        weight = np.array([1.2, 1.0, 1.0, 1.2, 0.8, 0.5])
        for sf in (1.0, -1.0):
            q4, q5 = np.arctan2(sf * M[:, 1, 2], sf * M[:, 0, 2]), sf * np.arctan2(np.hypot(M[:, 0, 2], M[:, 1, 2]), M[:, 2, 2])
            q6 = np.arctan2(sf * M[:, 2, 1], -sf * M[:, 2, 0])
            for turn in (0.0, 2.0 * np.pi, -2.0 * np.pi):
                q = np.stack([q1, q2, q3, q4, q5, q6 + turn], axis=1)
                room = np.minimum(q - self.lower, self.upper - q).min(1)
                far = np.linalg.norm((q - q_ref) * weight, axis=1) + 6.0 * np.maximum(0.0, 0.08 - room)
                far[(room < 0.0) | (np.abs(cb) > 1.0)] = np.inf
                better = far < cost
                best[better], cost[better] = q[better], far[better]
        return best, np.isfinite(cost)

    def fk_batch(self, q: np.ndarray) -> dict[str, np.ndarray]:
        """(N, 6) -> link1..link6 在 left_base 下的位姿 (N, 4, 4)。"""
        T, out = np.tile(np.eye(4), (len(q), 1, 1)), {}
        for i, (name, T_fix) in enumerate(zip(_LINK_NAMES, _JOINT_FIXED_T)):
            Rz = np.tile(np.eye(4), (len(q), 1, 1))
            Rz[:, 0, 0] = Rz[:, 1, 1] = np.cos(q[:, i])
            Rz[:, 1, 0] = np.sin(q[:, i])
            Rz[:, 0, 1] = -Rz[:, 1, 0]
            T = T @ T_fix @ Rz
            out[name] = T
        return out

    def jacobian_link6(self, q: np.ndarray) -> np.ndarray:
        """计算 link6 原点在基座坐标系下的 6x6 几何雅可比 [Jv; Jw]。"""
        poses = self.link_poses(q)
        p_end = poses["link6"][:3, 3]
        J = np.zeros((6, 6), dtype=np.float64)
        for i, name in enumerate(_LINK_NAMES):
            T_i = poses[name]
            z_i = T_i[:3, 2]
            p_i = T_i[:3, 3]
            J[:3, i] = np.cross(z_i, p_end - p_i)
            J[3:, i] = z_i
        return J

    def nudge(self, q0: np.ndarray, T: np.ndarray) -> np.ndarray:
        """从 q0 挪几毫米、几度到 link6 位姿 T。指尖的位置要准，姿态允许差一点点：手腕接近伸直时，姿态也要分毫不差的话关节 4、6 会甩开几十度。"""
        q, free = np.array(q0, dtype=np.float64), np.ones(6, dtype=bool)
        for _ in range(6):
            P, J = self.fk_link6(q), self.jacobian_link6(q)
            lever = TIP_Z_M * P[:3, 2]
            move = (T[:3, 3] + TIP_Z_M * T[:3, 2]) - (P[:3, 3] + lever)
            turn = sum(np.cross(P[:3, k], T[:3, k]) for k in range(3)) / 2.0
            A = np.vstack([(J[:3] + np.cross(J[3:].T, lever).T) / 0.0005, J[3:] / 0.02, np.eye(6) / 0.1])        # 差 0.5 mm、1 度、关节多转 6 度，一样难受
            q[free] += np.linalg.lstsq(A[:, free], np.concatenate([move / 0.0005, turn / 0.02, (q0 - q) / 0.1]), rcond=None)[0]
            free &= (q >= self.lower) & (q <= self.upper)        # 到限位的关节停在那里，别的关节接着补
            q = np.clip(q, self.lower, self.upper)
        return q

    def dls_ik_link6(
        self,
        T_link6: np.ndarray,
        q_init: np.ndarray,
        *,
        rot_weight: float = 0.25,
        max_iter: int = 80,
        damping: float = 0.025,
    ) -> tuple[np.ndarray, float, float]:
        """阻尼最小二乘 IK（用于解析无解时支持宽松姿态抬升，或精修近种子解）。"""
        p_des = np.asarray(T_link6[:3, 3], dtype=np.float64)
        R_des = np.asarray(T_link6[:3, :3], dtype=np.float64)
        q = np.clip(np.asarray(q_init, dtype=np.float64), self.lower, self.upper)
        W = np.array([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight], dtype=np.float64)
        eye = np.eye(6, dtype=np.float64)
        pos_err = rot_err = np.inf
        for _ in range(max_iter):
            T_cur = self.fk_link6(q)
            e_p = p_des - T_cur[:3, 3]
            R_err = R_des @ T_cur[:3, :3].T
            e_r = Rotation.from_matrix(R_err).as_rotvec()
            pos_err = float(np.linalg.norm(e_p))
            rot_err = float(np.linalg.norm(e_r))
            if pos_err < 1e-4 and rot_err < 5e-4:
                break
            e = np.concatenate([e_p, e_r]) * W
            J = self.jacobian_link6(q) * W[:, None]
            dq = J.T @ np.linalg.solve(J @ J.T + (damping**2) * eye, e)
            dq = np.clip(dq, -0.25, 0.25)
            q = np.clip(q + dq, self.lower, self.upper)
        # 最终复核误差
        T_cur = self.fk_link6(q)
        pos_err = float(np.linalg.norm(p_des - T_cur[:3, 3]))
        rot_err = float(np.linalg.norm(Rotation.from_matrix(R_des @ T_cur[:3, :3].T).as_rotvec()))
        return q, pos_err, rot_err

    def solve_link6(
        self,
        T_link6: np.ndarray,
        q_ref: np.ndarray | None = None,
        *,
        pos_tol_m: float = 0.002,
        rot_tol_rad: float = 0.03,
        allow_relaxed_rot: bool = False,
        rot_weight: float = 0.25,
    ) -> tuple[np.ndarray, float, float] | None:
        """优先精确解析 IK（选离 q_ref 最近且关节余量充足的分支），无解时回退多初值 DLS。"""
        ref = self.rig.park if q_ref is None else np.asarray(q_ref, dtype=np.float64)
        cands: list[tuple[np.ndarray, float, float]] = []

        for q in self.analytic_ik_link6(T_link6):
            T_chk = self.fk_link6(q)
            pe = float(np.linalg.norm(T_link6[:3, 3] - T_chk[:3, 3]))
            re = float(np.linalg.norm(Rotation.from_matrix(T_link6[:3, :3] @ T_chk[:3, :3].T).as_rotvec()))
            if pe <= pos_tol_m and re <= rot_tol_rad:
                cands.append((q, pe, re))

        if not cands and allow_relaxed_rot:
            seed_list = [ref] + self.seeds[:4]
            for s in seed_list:
                q, pe, re = self.dls_ik_link6(T_link6, s, rot_weight=0.08)
                if self.in_limits(q) and pe <= pos_tol_m and re <= 0.65:
                    cands.append((q, pe, re))

        if not cands:
            return None

        # 评分：兼顾靠近参考关节角（避免手腕大幅翻转）与远离限位
        def _cost(item: tuple[np.ndarray, float, float]) -> float:
            q, pe, re = item
            dist = float(np.linalg.norm((q - ref) * np.array([1.2, 1.0, 1.0, 1.2, 0.8, 0.5])))
            clr = self.clearance(q)
            pen = max(0.0, 0.08 - clr) * 6.0
            return dist + pen + 5.0 * pe + 0.5 * re

        cands.sort(key=_cost)
        return cands[0]

"""PiPER 左臂真实碰撞网格（含腕部 D435 相机与支架）与工作台固定障碍 + 实时 RGB-D 点云避障检查。

网格来源：models/piper/Collision/*.obj 与 models/piper/wrist_camera_points.npy（与 piper-coffee 同源）。
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import MODELS_DIR
from .config import BenchConfig
from .kinematics import PiperKinematics

COLLISION_DIR = MODELS_DIR / "piper" / "Collision"
WRIST_CAM_PTS_PATH = MODELS_DIR / "piper" / "wrist_camera_points.npy"
FINGER_ORIGIN_Z = 0.13803
LINKS = ("link1", "link2", "link3", "link4", "link5", "link6")
MOUNT_BOX = ((-0.10, -0.03, 0.0), (-0.03, 0.03, 0.06))
CAMERA_BOX = ((-0.0125, -0.0125, -0.021), (0.0775, 0.0125, 0.004))
TOP_CAMERA_LO_M, TOP_CAMERA_HI_M = np.array([0.03, 0.06, 0.03]), np.array([0.015, 0.06, 0.03])
BOARD_EDGE_M = 0.03          # 木板比抓取范围大出来的边
FINGER_BOARD_GAP_M = 0.001   # 手指离板面最少留多少（抓取本身按 1.5~3 mm 规划）
BODY_BOARD_GAP_M = 0.006     # 掌面、腕部相机、连杆离板面最少留多少


@functools.cache
def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    for row in path.read_text(encoding="utf-8").splitlines():
        if row.startswith("v "):
            verts.append([float(x) for x in row.split()[1:4]])
        elif row.startswith("f "):
            c = [int(x.split("/")[0]) - 1 for x in row.split()[1:]]
            faces += [(c[0], c[k], c[k + 1]) for k in range(1, len(c) - 1)]
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _spread(path: Path, n: int, seed: int) -> np.ndarray:
    v, f = _read_obj(path)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(f), n, p=area / area.sum())
    st = rng.random((n, 2))
    st = np.where(st.sum(1, keepdims=True) > 1.0, 1.0 - st, st)
    return a[pick] + st[:, :1] * (b - a)[pick] + st[:, 1:] * (c - a)[pick]


@functools.cache
def _surface(name: str, spacing: float) -> np.ndarray:
    path = COLLISION_DIR / f"{name}_acd.obj"
    v, f = _read_obj(path)
    area = np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum() / 2.0
    pts = np.concatenate([v, _spread(path, int(np.ceil(2.2 * area / spacing**2)), 7)])
    _, first = np.unique(np.round(pts / (spacing * 0.6)).astype(int), axis=0, return_index=True)
    return pts[first]


def _box_points(low: tuple[float, float, float], high: tuple[float, float, float], n: int = 4) -> np.ndarray:
    axes = [np.linspace(a, b, n) for a, b in zip(low, high)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid[np.any((grid == np.array(low)) | (grid == np.array(high)), axis=1)]


def _box_gap(points: np.ndarray, low: np.ndarray, high: np.ndarray) -> float:
    outside = np.maximum(np.maximum(low - points, points - high), 0.0)
    return float(np.linalg.norm(outside, axis=1).min())


@functools.cache
def _gripper_pts() -> np.ndarray:
    return _surface("gripper_base_v100", 0.008)


@functools.cache
def _finger_pts(opening_mm: int) -> tuple[np.ndarray, np.ndarray]:
    """完全对齐 piper-coffee/coffee/arm/shape.py 的 link7/link8 手指碰撞网格变换。"""
    half = np.array([0.0, 0.0, float(opening_mm) * 0.0005], dtype=np.float64)
    stand = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    flip = np.diag([-1.0, -1.0, 1.0])
    left = (flip @ stand @ (_surface("link8", 0.007) + half).T).T + np.array([0.0, 0.0, FINGER_ORIGIN_Z])
    right = (stand @ (_surface("link7", 0.007) + half).T).T + np.array([0.0, 0.0, FINGER_ORIGIN_Z])
    return left, right


class CollisionChecker:
    """左臂整机（连杆 + 夹爪 + 腕部相机支架）对固定障碍与实时 RGB-D 点云的安全间隙检查。"""

    def __init__(self, cfg: BenchConfig, kin: PiperKinematics) -> None:
        self.cfg = cfg
        self.kin = kin
        fine = {"link1": 0.020, "link2": 0.015, "link3": 0.014, "link4": 0.011, "link5": 0.009, "link6": 0.009}
        self.links = {name: _surface(name, sp) for name, sp in fine.items()}

        up, side, ahead, tilt = cfg.bench["wrist_camera_mount"]
        t = np.radians(float(tilt))
        forward = np.array([np.sin(t), 0.0, np.cos(t)])
        down = np.array([np.cos(t), 0.0, -np.sin(t)])
        turn = np.column_stack([np.cross(down, forward), down, forward])
        self.camera_body = _box_points(*CAMERA_BOX, n=3) @ turn.T + np.array([-up, side, ahead])
        cad_cam = np.load(WRIST_CAM_PTS_PATH).astype(np.float64)[::4]
        self.camera_all = np.concatenate([cad_cam, self.camera_body, _box_points(*MOUNT_BOX, n=3)], axis=0)

        # 固定工作台障碍盒（left_base 坐标系）：中立柱 + 咖啡机包络盒
        post = cfg.bench["post_box_left"]
        machine = cfg.bench["machine_box_left"]
        self.fixed_boxes = [
            ("post", np.asarray(post[0], dtype=np.float64), np.asarray(post[1], dtype=np.float64)),
            ("machine", np.asarray(machine[0], dtype=np.float64), np.asarray(machine[1], dtype=np.float64)),
        ]
        # 两台俯视相机（机身宽的方向沿 y）和它们到立柱的支架
        post_lo = self.fixed_boxes[0][1]
        for name in ("cam_high", "cam_low"):
            c = cfg.T_left_from_cam(name)[:3, 3]
            self.fixed_boxes.append((name, c - TOP_CAMERA_LO_M, c + TOP_CAMERA_HI_M))
            lo, hi = np.array([post_lo[0], post_lo[1], c[2] - 0.03]), np.array([c[0], c[1] + 0.02, c[2] + 0.03])
            self.fixed_boxes.append((f"{name}_mount", lo, hi))
        self.other_arm_y = float(cfg.safety.get("other_arm_y_limit_m", cfg.bench["other_arm_y_left"]))
        self.table_below_board = float(cfg.safety["table_below_board_m"])

    def arm_points(self, q: np.ndarray, opening_m: float = 0.095) -> dict[str, np.ndarray]:
        poses = self.kin.link_poses(q)
        out: dict[str, np.ndarray] = {}
        for name, local in self.links.items():
            T = poses[name]
            out[name] = local @ T[:3, :3].T + T[:3, 3]
        T6 = poses["link6"]
        R6, t6 = T6[:3, :3], T6[:3, 3]
        fl, fr = _finger_pts(int(round(np.clip(opening_m, 0.0, 0.10) * 1000)))
        out["gripper"] = _gripper_pts() @ R6.T + t6
        out["finger_l"] = fl @ R6.T + t6
        out["finger_r"] = fr @ R6.T + t6
        out["camera"] = self.camera_all @ R6.T + t6
        out["camera_body"] = self.camera_body @ R6.T + t6
        return out

    def all_arm_cloud(self, q: np.ndarray, opening_m: float = 0.095) -> np.ndarray:
        pts = self.arm_points(q, opening_m)
        return np.concatenate([pts[k] for k in ("link1", "link2", "link3", "link4", "link5", "link6", "gripper", "finger_l", "finger_r", "camera")], axis=0)

    def check_state(
        self,
        q: np.ndarray,
        opening_m: float,
        *,
        obs_tree: cKDTree | None = None,
        min_obs_gap: float | None = None,
        min_fixture_gap: float | None = None,
        min_table_gap: float | None = None,
        check_fingers_against_obs: bool = True,
        carried_radius_m: float = 0.0,
    ) -> tuple[bool, dict[str, float], str]:
        """检查单个关节构型的全套安全间隙。"""
        fw_lo, fw_hi = self.kin.rig.joint_limits[:, 0], self.kin.rig.joint_limits[:, 1]
        fw_margin = float(np.min(np.minimum(q - fw_lo, fw_hi - q)))
        if not np.all(np.isfinite(q)) or fw_margin < 0.012:
            return False, {"joint_margin": fw_margin}, f"joint_limit({fw_margin*1000:.1f}mrad)"

        min_obs = float(self.cfg.safety["min_obstacle_clearance_m"] if min_obs_gap is None else min_obs_gap)
        min_fix = float(self.cfg.safety["min_fixture_clearance_m"] if min_fixture_gap is None else min_fixture_gap)
        min_tbl = float(self.cfg.safety["min_table_clearance_m"] if min_table_gap is None else min_table_gap)

        p = self.arm_points(q, opening_m)
        moving = np.concatenate([p[k] for k in ("link3", "link4", "link5", "link6", "gripper", "finger_l", "finger_r", "camera")], axis=0)
        whole = np.concatenate([moving, p["link2"]], axis=0)
        base_links = np.concatenate([p[k] for k in ("link1", "link2", "link3", "link4")], axis=0)
        above = self.cfg.height_above_board(moving)
        n_fin = len(p["finger_l"]) + len(p["finger_r"])
        is_fin = np.zeros(len(moving), dtype=bool)
        is_fin[len(moving) - len(p["camera"]) - n_fin : len(moving) - len(p["camera"])] = True
        (x0, x1), (y0, y1) = self.cfg.board["x_range_m"], self.cfg.board["y_range_m"]
        over = (
            (moving[:, 0] > x0 - BOARD_EDGE_M) & (moving[:, 0] < x1 + BOARD_EDGE_M)
            & (moving[:, 1] > y0 - BOARD_EDGE_M) & (moving[:, 1] < y1 + BOARD_EDGE_M)
        )

        gaps: dict[str, float] = {
            "joint_margin": self.kin.clearance(q),
            "table_gap": float(above.min() + self.table_below_board),
            "finger_board_gap": float(above[over & is_fin].min()) if (over & is_fin).any() else 1.0,
            "body_board_gap": float(above[over & ~is_fin].min()) if (over & ~is_fin).any() else 1.0,
            "other_arm_gap": float(whole[:, 1].min() - self.other_arm_y),
            "cam_self_gap": float(cKDTree(base_links).query(p["camera_body"])[0].min()),
        }
        for name, lo, hi in self.fixed_boxes:
            gaps[f"{name}_gap"] = _box_gap(whole, lo, hi)

        if gaps["table_gap"] < min_tbl:
            return False, gaps, f"table_collision({gaps['table_gap']*1000:.1f}mm)"
        if gaps["finger_board_gap"] < FINGER_BOARD_GAP_M:
            return False, gaps, f"finger_board({gaps['finger_board_gap']*1000:.1f}mm)"
        if gaps["body_board_gap"] < BODY_BOARD_GAP_M:
            return False, gaps, f"body_board({gaps['body_board_gap']*1000:.1f}mm)"
        if gaps["other_arm_gap"] < 0.0:
            return False, gaps, f"other_arm_boundary({gaps['other_arm_gap']*1000:.1f}mm)"
        if gaps["cam_self_gap"] < 0.012:
            return False, gaps, f"wrist_cam_self({gaps['cam_self_gap']*1000:.1f}mm)"
        for name, _, _ in self.fixed_boxes:
            if gaps[f"{name}_gap"] < min_fix:
                return False, gaps, f"{name}_collision({gaps[f'{name}_gap']*1000:.1f}mm)"

        if obs_tree is not None:
            body_pts = np.concatenate([p[k] for k in ("link3", "link4", "link5", "link6", "gripper", "camera")], axis=0)
            d_body = float(obs_tree.query(body_pts)[0].min())
            d_obs = d_body
            if check_fingers_against_obs:
                finger_pts = np.concatenate([p["finger_l"], p["finger_r"]], axis=0)
                d_fin = float(obs_tree.query(finger_pts)[0].min())
                gaps["finger_obs_gap"] = d_fin
                d_obs = min(d_body, d_fin)
                if d_fin < min(min_obs, 0.009):
                    return False, gaps, f"finger_obs_collision({d_fin*1000:.1f}mm)"
            gaps["obs_gap"] = d_obs
            if d_body < min_obs:
                return False, gaps, f"obs_collision({d_body*1000:.1f}mm)"
            if carried_radius_m > 0.0:
                T_tcp = self.kin.fk_tool(q)
                d_carry = float(obs_tree.query(T_tcp[:3, 3])[0]) - carried_radius_m
                gaps["carry_gap"] = d_carry
                if d_carry < 0.008:
                    return False, gaps, f"carried_obj_collision({d_carry*1000:.1f}mm)"

        return True, gaps, "ok"

    def check_segment(
        self,
        q_start: np.ndarray,
        q_end: np.ndarray,
        opening_m: float,
        *,
        step_rad: float = 0.035,
        obs_tree: cKDTree | None = None,
        min_obs_gap: float | None = None,
        check_fingers_against_obs: bool = True,
        carried_radius_m: float = 0.0,
    ) -> tuple[bool, str, float]:
        """稠密插值检查一段关节轨迹的避障安全性，返回 (ok, reason, min_obs_gap)。"""
        dq = float(np.max(np.abs(q_end - q_start)))
        n = max(2, int(np.ceil(dq / step_rad)) + 1)
        worst_obs = 999.0
        for alpha in np.linspace(0.0, 1.0, n):
            q = (1.0 - alpha) * q_start + alpha * q_end
            ok, gaps, reason = self.check_state(
                q,
                opening_m,
                obs_tree=obs_tree,
                min_obs_gap=min_obs_gap,
                check_fingers_against_obs=check_fingers_against_obs,
                carried_radius_m=carried_radius_m,
            )
            if "obs_gap" in gaps:
                worst_obs = min(worst_obs, gaps["obs_gap"])
            if not ok:
                return False, f"alpha={alpha:.2f}:{reason}", worst_obs
        return True, "ok", worst_obs

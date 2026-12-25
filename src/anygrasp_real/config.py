"""加载已标定的相机外参、PiPER 左臂参数以及木板/篮子任务工作区配置（全部在 left_base 坐标系）。"""

from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import CONFIG_DIR
from .lens import Lens


RIM_M = 0.017              # 木板每边比抓取范围多出这么多，再往外就掉下去了（真实照片上量的）
EDGE_RAD = 0.014            # 目标离固件的限位至少留这么多（0.8°）
SAG_RAD = 0.10              # 断电以后，关节会被自重压到限位外面：最多这么多（5.7°，实测 1.8°），再多就是读数不对


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclasses.dataclass(frozen=True)
class ArmRig:
    """左臂 CAN、标定偏置、固件限位与默认停靠位。"""

    side: str
    channel: str
    joint_signs: list[float]
    joint_offsets_rad: list[float]
    limits_deg: list[list[float]]
    limit_margin_rad: float
    park_rad: list[float]
    tool_past_fingertips_m: float
    speed_percent: int
    grip_force_n: float
    ik_seeds_rad: list[list[float]]
    look_joint1_deg: float | None = None    # 拍照时关节 1 转到哪（其余关节同停靠位），让手臂不挡木板；None = 就在停靠位拍

    @property
    def look(self) -> np.ndarray:
        """拍照位。"""
        q = self.park.copy()
        if self.look_joint1_deg is not None:
            q[0] = np.radians(self.look_joint1_deg)
        return q

    @property
    def park(self) -> np.ndarray:
        return np.asarray(self.park_rad, dtype=np.float64)

    @property
    def signs(self) -> np.ndarray:
        return np.asarray(self.joint_signs, dtype=np.float64)

    @property
    def offsets(self) -> np.ndarray:
        return np.asarray(self.joint_offsets_rad, dtype=np.float64)

    @property
    def reading_limits(self) -> np.ndarray:
        """(6, 2) 固件原始读数限位（rad）。"""
        return np.radians(np.asarray(self.limits_deg, dtype=np.float64))

    @property
    def joint_limits(self) -> np.ndarray:
        """(6, 2) 标定模型关节角限位（rad），满足 reading = sign * model + offset。"""
        lo_hi = (self.reading_limits - self.offsets[:, None]) * self.signs[:, None]
        return np.sort(lo_hi, axis=1)

    @property
    def plan_lower(self) -> np.ndarray:
        return self.joint_limits[:, 0] + self.limit_margin_rad

    @property
    def plan_upper(self) -> np.ndarray:
        return self.joint_limits[:, 1] - self.limit_margin_rad

    def inside(self, q: np.ndarray) -> np.ndarray:
        """把关节角挪回限位里面。断电折叠着的时候，关节 2、3 会被自重压到限位外面一两度；差得太多说明读数不对，抛 ValueError。"""
        q = np.asarray(q, dtype=np.float64)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("左臂的读数不完整。检查左臂的电源和 CAN 线")
        lo, hi = self.joint_limits.T
        out = np.clip(q, lo + EDGE_RAD, hi - EDGE_RAD)
        far = np.flatnonzero(np.abs(out - q) > SAG_RAD + EDGE_RAD)
        if len(far):
            raise ValueError("左臂的读数不对。" + "、".join(f"关节 {i + 1} 是 {np.degrees(q[i]):.0f}°" for i in far) + "，超出限位太多，可能是零点变了，先别动它")
        return out

    def folded(self, q: np.ndarray) -> bool:
        """是不是断电以后折叠着趴在那里（关节 2、3 都靠着限位）。"""
        lo, hi = self.joint_limits.T
        return bool(q[1] < lo[1] + 0.06 and q[2] > hi[2] - 0.06)

    def model_to_raw(self, q_model: np.ndarray) -> np.ndarray:
        return self.signs * np.asarray(q_model, dtype=np.float64) + self.offsets

    def raw_to_model(self, q_raw: np.ndarray) -> np.ndarray:
        return (np.asarray(q_raw, dtype=np.float64) - self.offsets) * self.signs


def apply(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """(4, 4) 变换作用在 (N, 3) 点上。"""
    return np.asarray(pts, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]


@dataclasses.dataclass(frozen=True)
class BenchConfig:
    cameras: dict[str, Any]
    rig: dict[str, Any]
    task: dict[str, Any]
    left_arm: ArmRig

    def T_left_from_cam(self, name: str) -> np.ndarray:
        return np.asarray(self.cameras[name]["left_base_from_camera"], dtype=np.float64)

    def lens(self, name: str) -> Lens:
        return Lens.from_json(self.cameras[name].get("lens"))

    @functools.cached_property
    def T_left_nominal(self) -> np.ndarray:
        """标定时的木板坐标系 → left_base。木板坐标系：z=0 就是木板上表面，x/y 和 left_base 基本同向，原点附近数值也一致。

        手臂底座相对木板有一点倾斜，所以在 left_base 里板面不是水平的；找物体、算抓取都在木板坐标系里做，最后再换回来。
        """
        b = self.board
        cx, cy = (float(v) for v in b["centre_xy_m"])
        ax, ay = (float(v) for v in b["slope_xy"])
        n = np.array([-ax, -ay, 1.0])
        n /= np.linalg.norm(n)
        x = np.array([1.0, 0.0, 0.0]) - n[0] * n
        x /= np.linalg.norm(x)
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, np.cross(n, x), n])
        T[:3, 3] = np.array([cx, cy, float(b["surface_z_m"])]) - T[:3, :3] @ np.array([cx, cy, 0.0])
        return T

    @functools.cached_property
    def T_left_board(self) -> np.ndarray:
        """木板坐标系 → left_base。木板挪过的话（见 place_board），坐标系跟着木板走，抓取范围的数字不变。"""
        return self.T_left_nominal

    @functools.cached_property
    def T_board_left(self) -> np.ndarray:
        return np.linalg.inv(self.T_left_board)

    def place_board(self, dx: float, dy: float, turn: float) -> None:
        """木板在桌上挪了：比标定时挪了 dx、dy 米，绕中心转了 turn 弧度。之后所有用这份配置的地方都按新位置算。"""
        middle = np.array([np.mean(self.board["x_range_m"]), np.mean(self.board["y_range_m"])])
        c, s = np.cos(turn), np.sin(turn)
        move = np.eye(4)
        move[:2, :2] = [[c, -s], [s, c]]
        move[:2, 3] = middle + [dx, dy] - move[:2, :2] @ middle
        self.__dict__["T_left_board"] = self.T_left_nominal @ move
        self.__dict__["T_board_left"] = np.linalg.inv(self.T_left_board)

    def height_above_board(self, pts_left: np.ndarray) -> np.ndarray:
        """left_base 里的点离木板上表面（及其延伸平面）的高度，米。"""
        T = self.T_board_left
        return np.asarray(pts_left) @ T[2, :3] + T[2, 3]

    def cam_serial(self, name: str) -> str:
        return str(self.cameras[name]["serial"])

    @property
    def bench(self) -> dict[str, Any]:
        return self.rig["bench"]

    @property
    def motion(self) -> dict[str, Any]:
        return self.rig["motion"]

    @property
    def board(self) -> dict[str, Any]:
        return self.task["board"]

    @property
    def basket(self) -> dict[str, Any]:
        return self.task["basket"]

    @property
    def safety(self) -> dict[str, Any]:
        return self.task["safety"]


def load_bench_config(config_dir: Path = CONFIG_DIR) -> BenchConfig:
    cameras = load_json(config_dir / "cameras.json")
    rig = load_json(config_dir / "rig.json")
    task = load_json(config_dir / "task_roi.json")
    left_arm = ArmRig(side="left", **rig["arms"]["left"])
    return BenchConfig(cameras=cameras, rig=rig, task=task, left_arm=left_arm)

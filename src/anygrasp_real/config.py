"""加载已标定的相机外参、PiPER 左臂参数以及木板/篮子任务工作区配置（全部在 left_base 坐标系）。"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np

from . import CONFIG_DIR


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

    def model_to_raw(self, q_model: np.ndarray) -> np.ndarray:
        return self.signs * np.asarray(q_model, dtype=np.float64) + self.offsets

    def raw_to_model(self, q_raw: np.ndarray) -> np.ndarray:
        return (np.asarray(q_raw, dtype=np.float64) - self.offsets) * self.signs


@dataclasses.dataclass(frozen=True)
class BenchConfig:
    cameras: dict[str, Any]
    rig: dict[str, Any]
    task: dict[str, Any]
    left_arm: ArmRig

    def T_left_from_cam(self, name: str) -> np.ndarray:
        return np.asarray(self.cameras[name]["left_base_from_camera"], dtype=np.float64)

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

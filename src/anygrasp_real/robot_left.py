"""PiPER 左臂（can_l_follower）独立安全驱动：默认严格只读；执行模式具备进程锁、限速、追踪误差保护与随时急停保持。

底层完全对齐 piper-coffee/coffee/arm/driver.py 与 third_party/robosyn/real_robot/hardware.py。
"""

from __future__ import annotations

import fcntl
import os
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import THIRD_PARTY_DIR
from .config import ArmRig

ROBOSYN_DIR = THIRD_PARTY_DIR / "robosyn"
for _p in (str(ROBOSYN_DIR), str(THIRD_PARTY_DIR)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

HZ = 50.0
MAX_STEP_RAD = 0.035        # 单步发送最大关节变化（50Hz 下最大 1.75 rad/s）
TRACK_TOL_RAD = 0.25        # 实测与指令偏差超过此值立即停机
SETTLE_TOL_RAD = 0.012      # 到位判据
SETTLE_TIMEOUT_S = 3.0


class RobotError(RuntimeError):
    """硬件通信、报警或安全拦截异常。"""


class OperatorStopped(SystemExit):
    """操作员触发停止/Ctrl-C，手臂已锁定当前位置。"""


def _lock_channel(channel: str) -> int:
    path = Path(f"/tmp/piper-anygrasp-{channel}.lock")
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise RobotError(f"{channel} 已被另一个抓取进程锁定（{path}）") from exc
    return fd


def _raw_joints(robot, max_age_s: float | None = 0.5) -> list[float] | None:
    found = []
    for fn in (robot.get_joint_angles, getattr(robot, "get_leader_joint_angles", lambda: None)):
        msg = fn()
        if msg is not None and getattr(msg, "msg", None) is not None:
            found.append((float(getattr(msg, "timestamp", 0.0) or 0.0), [float(v) for v in msg.msg]))
    if not found:
        return None
    stamp, joints = max(found, key=lambda x: x[0])
    if max_age_s is not None and stamp > 0 and time.time() - stamp > max_age_s:
        return None
    return joints


class SafeLeftArm:
    """左臂接口。moves=False 时严格只读，绝不发送任何使能或运动帧。"""

    def __init__(
        self,
        rig: ArmRig,
        *,
        moves: bool = False,
        speed_percent: int = 25,
        grip_force_n: float = 2.0,
        stop_event: threading.Event | None = None,
    ) -> None:
        from real_robot import conversions, hardware

        self.rig = rig
        self.moves = moves
        self.speed_percent = int(np.clip(speed_percent, 10, 50))
        self.grip_force_n = float(np.clip(grip_force_n, 0.5, 3.0))
        self._lock_fd = _lock_channel(rig.channel) if moves else None
        self._last_cmd: np.ndarray | None = None
        self._grip_target_m: float = 0.095
        self._stop_flag = False
        self._stop_event = stop_event
        self._prev_sigint = None
        self.gripper_width_m = float("nan")
        self._arm = None

        self._safety = conversions.SafetyFilter(
            max_joint_step_rad=MAX_STEP_RAD,
            joint_limit_margin_rad=0.012,
            joint_limits_rad=rig.reading_limits,
        )
        arm_cfg = hardware.ArmConfig(
            channel=rig.channel,
            firmware="auto",
            interface="socketcan",
            calibration=conversions.ArmCalibration(
                signs=tuple(rig.joint_signs),
                offsets_rad=tuple(rig.joint_offsets_rad),
            ),
        )

        def _connect(send_commands: bool):
            return hardware.PiperArm(
                arm_cfg,
                send_commands=send_commands,
                speed_percent=self.speed_percent,
                gripper_force_n=self.grip_force_n,
                gripper_max_mm=100.0,
            )

        try:
            self._arm = _connect(False)
            hardware._wait_for(lambda: _raw_joints(self._arm._robot), f"{rig.channel} 关节反馈", 3.0)
            time.sleep(hardware.JOINT_FRAMES_S)
            if moves:
                self._arm.check_status()
                q_now, w_now = self._arm.read()
                w_hold = float(np.clip(w_now if np.isfinite(w_now) else 0.095, 0.0, 0.098))
                self.gripper_width_m = w_hold
                self._grip_target_m = w_hold
                disconnect = getattr(self._arm._robot, "disconnect", None)
                if disconnect is not None:
                    disconnect()
                self._arm = _connect(True)
                # 接管瞬间先保持当前夹爪开度与当前关节角，避免跳回历史目标
                self._send_gripper(w_hold, self.grip_force_n)
                self._last_cmd = np.asarray(q_now, dtype=np.float64).copy()
                self._send_joints(self._last_cmd)
                if threading.current_thread() is threading.main_thread():
                    self._prev_sigint = signal.getsignal(signal.SIGINT)
                    signal.signal(signal.SIGINT, self._on_sigint)
        except Exception as exc:
            self.close()
            raise RobotError(f"初始化左臂 {rig.channel} 失败：{exc}") from exc

    def _on_sigint(self, _signum, _frame) -> None:
        self._stop_flag = True

    def _is_stopped(self) -> bool:
        return self._stop_flag or (self._stop_event is not None and self._stop_event.is_set())

    def read(self) -> tuple[np.ndarray, float]:
        """读取当前标定模型关节角 q (rad) 与夹爪开度 (m)。"""
        assert self._arm is not None
        if self.moves:
            self._arm.check_status()
            q, w = self._arm.read()
            self.gripper_width_m = float(w)
            return np.asarray(q, dtype=np.float64), float(w)
        raw = _raw_joints(self._arm._robot, 0.5)
        if raw is None:
            raise RobotError(f"{self.rig.channel} 超过 0.5s 无新关节帧")
        q_model = self.rig.raw_to_model(np.asarray(raw, dtype=np.float64))
        w = float("nan")
        try:
            _, w = self._arm.read()
            w = float(w)
        except Exception:
            pass
        self.gripper_width_m = w
        return q_model, w

    def _send_gripper(self, width_m: float, force_n: float | None = None) -> None:
        assert self._arm is not None
        val = float(np.clip(width_m, 0.0, 0.098))
        force = self.grip_force_n if force_n is None else float(np.clip(force_n, 0.5, 3.0))
        self._grip_target_m = val
        for _ in range(5):
            self._arm._gripper.move_gripper_m(value=val, force=force)
            time.sleep(0.02)

    def _send_joints(self, q_model: np.ndarray) -> None:
        if not self.moves:
            raise RobotError("当前为只读模式，禁止下发关节指令")
        assert self._arm is not None
        q_arr = np.asarray(q_model, dtype=np.float64)
        prev = self._last_cmd if self._last_cmd is not None else self.read()[0]
        limited, largest = self._safety.limit_step(q_arr, prev)
        if largest > MAX_STEP_RAD + 1e-6:
            raise RobotError(f"单步关节跳变 {largest:.3f} rad 超过安全上限 {MAX_STEP_RAD} rad，已拦截")
        self._arm.command(limited, self._grip_target_m, self._safety)
        self._last_cmd = limited.copy()

    def hold_here(self) -> None:
        if not self.moves or self._arm is None:
            return
        try:
            self._last_cmd = None
            q, _ = self.read()
            self._send_joints(q)
        except Exception:
            pass

    def move_to(self, q_target: np.ndarray, *, max_joint_speed_rad_s: float = 0.45, label: str = "") -> np.ndarray:
        """50Hz 平滑插值移动到目标关节角，实时监控追踪误差与停止信号。"""
        if not self.moves:
            raise RobotError("只读模式禁止运动")
        q_target = np.asarray(q_target, dtype=np.float64)
        q_cur, _ = self.read()
        dist = float(np.max(np.abs(q_target - q_cur)))
        if dist < 1e-4:
            return q_cur

        # 根据最大单步限幅（<= 0.025 rad/step）与速度上限共同决定步数，保证绝不触发单步跳变拦截
        duration = max(0.40, dist / max(0.10, float(max_joint_speed_rad_s)))
        min_steps_for_step_cap = int(np.ceil(dist * np.pi / 2.0 / 0.024))
        steps = max(12, int(np.ceil(duration * HZ)), min_steps_for_step_cap)
        self._last_cmd = q_cur.copy()
        t_start = time.monotonic()

        for i in range(1, steps + 1):
            if self._is_stopped():
                self.hold_here()
                raise OperatorStopped("收到停止指令，左臂已立即保持在当前位置")
            s = 0.5 * (1.0 - np.cos(np.pi * i / steps))
            q_cmd = (1.0 - s) * q_cur + s * q_target
            self._send_joints(q_cmd)

            q_meas, _ = self.read()
            track_err = float(np.max(np.abs(q_meas - q_cmd)))
            if track_err > TRACK_TOL_RAD:
                self.hold_here()
                raise RobotError(f"运动段 [{label}] 追踪误差过大（{track_err:.3f} rad），可能遇阻，已停机保护")

            due = t_start + i / HZ
            sleep_s = due - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)

        deadline = time.monotonic() + SETTLE_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._is_stopped():
                self.hold_here()
                raise OperatorStopped("收到停止指令，左臂已立即保持在当前位置")
            self._send_joints(q_target)
            q_meas, _ = self.read()
            if float(np.max(np.abs(q_meas - q_target))) < SETTLE_TOL_RAD:
                return q_meas
            time.sleep(1.0 / HZ)
        return self.read()[0]

    def move_path(
        self,
        waypoints: list[np.ndarray],
        *,
        max_joint_speed_rad_s: float = 0.30,
        label: str = "",
    ) -> np.ndarray:
        """沿笛卡尔插值得到的多个关节路径点 50Hz 连续平滑运动（无中途停顿，保证直线接近物体不扫偏）。"""
        if not self.moves:
            raise RobotError("只读模式禁止运动")
        if not waypoints:
            return self.read()[0]
        q_cur, _ = self.read()
        pts = [q_cur] + [np.asarray(w, dtype=np.float64) for w in waypoints]
        # 按各段最大关节变化量拼接 50Hz 连续采样序列
        dense: list[np.ndarray] = []
        for a, b in zip(pts[:-1], pts[1:]):
            dist = float(np.max(np.abs(b - a)))
            if dist < 1e-4:
                continue
            seg_t = max(0.08, dist / max(0.08, float(max_joint_speed_rad_s)))
            n = max(4, int(np.ceil(seg_t * HZ)), int(np.ceil(dist / 0.020)))
            for k in range(1, n + 1):
                u = k / n
                dense.append((1.0 - u) * a + u * b)
        if not dense:
            return q_cur

        self._last_cmd = q_cur.copy()
        t_start = time.monotonic()
        for i, q_cmd in enumerate(dense, start=1):
            if self._is_stopped():
                self.hold_here()
                raise OperatorStopped("收到停止指令，左臂已立即保持在当前位置")
            self._send_joints(q_cmd)
            q_meas, _ = self.read()
            track_err = float(np.max(np.abs(q_meas - q_cmd)))
            if track_err > TRACK_TOL_RAD:
                self.hold_here()
                raise RobotError(f"直线段 [{label}] 追踪误差过大（{track_err:.3f} rad），可能遇阻，已停机保护")
            sleep_s = (t_start + i / HZ) - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)

        q_end = dense[-1]
        deadline = time.monotonic() + SETTLE_TIMEOUT_S
        while time.monotonic() < deadline:
            if self._is_stopped():
                self.hold_here()
                raise OperatorStopped("收到停止指令，左臂已立即保持在当前位置")
            self._send_joints(q_end)
            q_meas, _ = self.read()
            if float(np.max(np.abs(q_meas - q_end))) < SETTLE_TOL_RAD:
                return q_meas
            time.sleep(1.0 / HZ)
        return self.read()[0]

    def set_gripper(self, width_m: float, *, wait_s: float = 0.8, force_n: float | None = None) -> float:
        """设置夹爪目标开度并等待稳定，返回实测夹爪开度（米）。"""
        if not self.moves:
            raise RobotError("只读模式禁止操作夹爪")
        self._send_gripper(width_m, force_n)
        end = time.monotonic() + wait_s
        last_w = self._grip_target_m
        while time.monotonic() < end:
            if self._is_stopped():
                self.hold_here()
                raise OperatorStopped("收到停止指令，已停止夹爪动作")
            _, last_w = self.read()
            time.sleep(0.05)
        return last_w

    def adaptive_pinch(self, start_open_m: float, *, min_width_m: float = 0.001, force_n: float | None = None) -> float:
        """自适应力控分步合爪：平稳收紧直至检测到物体接触阻力，再轻压 5mm 锁定（适配薄/软/硬任意物体）。"""
        if not self.moves:
            raise RobotError("只读模式禁止操作夹爪")
        force = self.grip_force_n if force_n is None else float(np.clip(force_n, 0.5, 3.0))
        cur_target = float(np.clip(start_open_m, min_width_m, 0.095))
        last_w = cur_target
        contact_hits = 0
        while cur_target > min_width_m:
            if self._is_stopped():
                self.hold_here()
                raise OperatorStopped("收到停止指令，已中止合爪")
            cur_target = max(min_width_m, cur_target - 0.007)
            self._send_gripper(cur_target, force)
            time.sleep(0.10)
            _, last_w = self.read()
            if last_w - cur_target >= 0.0035:
                contact_hits += 1
                if contact_hits >= 2:
                    hold_target = max(min_width_m, last_w - 0.005)
                    self._send_gripper(hold_target, force)
                    time.sleep(0.30)
                    _, last_w = self.read()
                    return last_w
            else:
                contact_hits = 0
        time.sleep(0.30)
        _, last_w = self.read()
        return last_w

    def close(self) -> None:
        if self._prev_sigint is not None:
            try:
                signal.signal(signal.SIGINT, self._prev_sigint)
            except Exception:
                pass
            self._prev_sigint = None
        if self._arm is not None:
            try:
                if self.moves:
                    self.hold_here()
                disconnect = getattr(self._arm._robot, "disconnect", None)
                if disconnect is not None:
                    disconnect()
            except Exception:
                pass
            self._arm = None
        if self._lock_fd is not None:
            try:
                os.close(self._lock_fd)
            except Exception:
                pass
            self._lock_fd = None

    def __enter__(self) -> SafeLeftArm:
        return self

    def __exit__(self, *_) -> None:
        self.close()

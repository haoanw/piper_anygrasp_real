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
FINE_TOL_RAD = 0.003        # 抓取点的到位判据：手臂停稳后误差不到 0.1°，差得更多说明还在走，或者被顶住了
SETTLE_TIMEOUT_S = 3.0
APPROACH_TOL_RAD = 0.15     # 伸下去的途中落后指令这么多，说明手指撞到了东西
PRESSED_RAD = 0.008         # 到了终点还差这么多，说明手指顶在了东西上
GRIP_LAG_M = 0.0015         # 合爪时读数比目标大这么多，说明手指碰到了东西（咖啡程序在这只夹爪上验证过）
SQUEEZE_M = 0.005           # 碰到以后再收这么多，把东西夹紧
QUICK_M = 0.006             # 合爪的第一下收到比预计宽度窄这么多


class RobotError(RuntimeError):
    """硬件通信、报警或安全拦截异常。"""


class OperatorStopped(SystemExit):
    """操作员触发停止/Ctrl-C，手臂已锁定当前位置。"""


class Gripping:
    """合爪和"还夹着没有"的判断。只看读数跟不跟得上目标，不依赖读数的绝对零点。真机和仿真共用。

    使用者要提供 read()、_send_gripper() 和 _pause()。
    """

    _grip_target_m: float
    _holding = False

    def _keep_squeezing(self, w: float) -> None:
        """搬运时每个控制周期调用：物体在手里转动、变窄几毫米时，目标跟着往里收，否则手指停在旧目标上，夹紧力就没了。"""
        if self._holding and w - self._grip_target_m < SQUEEZE_M - GRIP_LAG_M:
            self._grip_target_m = max(0.0, w - SQUEEZE_M)

    def _wait_fingers(self) -> tuple[float, bool]:
        """等手指停下。返回 (读数, 是否没到目标就停了)，后者说明有东西挡着。"""
        w = self.read()[1]
        while w - self._grip_target_m >= GRIP_LAG_M:
            self._pause(0.2)
            before, w = w, self.read()[1]
            if before - w < 0.0004:
                return w, w - self._grip_target_m >= GRIP_LAG_M
        return w, False

    def squeeze(self, touched_m: float) -> None:
        """以手指现在的读数为准再收一点，把东西夹紧，之后搬运时一直保持。"""
        self._send_gripper(max(0.0, touched_m - SQUEEZE_M))
        self._pause(0.30)
        self._holding = True

    def close_on_object(self, width_m: float) -> float | None:
        """第一下快速收到比物体略窄，两根手指几乎同时碰到它；没碰到再一点点收，直到手指被挡住，然后夹紧。

        不能从宽处慢慢收：先碰到的那根手指会把又高又窄的东西推倒。返回碰到时的读数；收到底都没碰到返回 None。
        """
        self._send_gripper(min(self._grip_target_m, max(0.0, width_m - QUICK_M)))
        while True:
            w, blocked = self._wait_fingers()
            if blocked:
                self.squeeze(w)
                return w
            if self._grip_target_m <= 0.0:
                return None
            self._send_gripper(max(0.0, self._grip_target_m - 0.002))

    def still_holding(self) -> bool:
        """物体还在不在手里。手指已经收到目标时再往里收：一直收到底都没被挡住，说明手里空了。"""
        moved = False
        while True:
            w, blocked = self._wait_fingers()
            if blocked:
                if moved:
                    self.squeeze(w)
                return True
            if self._grip_target_m <= 0.0:
                self._holding = False
                return False
            self._send_gripper(max(0.0, self._grip_target_m - 0.003))
            moved = True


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


class SafeLeftArm(Gripping):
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
            self._check_stop()
            s = 0.5 * (1.0 - np.cos(np.pi * i / steps))
            q_cmd = (1.0 - s) * q_cur + s * q_target
            self._send_joints(q_cmd)

            q_meas, w = self.read()
            self._keep_squeezing(w)
            track_err = float(np.max(np.abs(q_meas - q_cmd)))
            if track_err > TRACK_TOL_RAD:
                self.hold_here()
                raise RobotError(f"运动段 [{label}] 追踪误差过大（{track_err:.3f} rad），可能遇阻，已停机保护")

            due = t_start + i / HZ
            sleep_s = due - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)

        return self._settle(q_target, SETTLE_TOL_RAD, SETTLE_TIMEOUT_S)

    def _settle(self, q_target: np.ndarray, tol_rad: float, timeout_s: float) -> np.ndarray:
        """停在目标上，直到误差小于 tol_rad 或超时。返回实测关节角。"""
        deadline = time.monotonic() + timeout_s
        while True:
            self._check_stop()
            self._send_joints(q_target)
            q_meas, w = self.read()
            self._keep_squeezing(w)
            if float(np.max(np.abs(q_meas - q_target))) < tol_rad or time.monotonic() > deadline:
                return q_meas
            time.sleep(1.0 / HZ)

    def _check_stop(self) -> None:
        if self._is_stopped():
            self.hold_here()
            raise OperatorStopped("收到停止指令，左臂已立即保持在当前位置")

    def _pause(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self._check_stop()
            time.sleep(min(0.05, max(0.0, end - time.monotonic())))

    def move_path(
        self,
        waypoints: list[np.ndarray],
        *,
        max_joint_speed_rad_s: float = 0.30,
        label: str = "",
    ) -> np.ndarray:
        """沿笛卡尔插值得到的多个关节路径点 50Hz 连续平滑运动（无中途停顿，保证直线接近物体不扫偏）。"""
        q_end, lag = self._follow(waypoints, max_joint_speed_rad_s, TRACK_TOL_RAD)
        if lag:
            raise RobotError(f"直线段 [{label}] 追踪误差过大（{lag:.3f} rad），可能遇阻，已停机保护")
        return self._settle(q_end, SETTLE_TOL_RAD, SETTLE_TIMEOUT_S)

    def approach(self, waypoints: list[np.ndarray], *, max_joint_speed_rad_s: float) -> float:
        """直线伸到抓取点。手指被顶住时不硬推：停在原地、卸掉压力。返回离抓取点还差多少（rad），走到了返回 0。"""
        q_end, lag = self._follow(waypoints, max_joint_speed_rad_s, APPROACH_TOL_RAD)
        if not lag:
            q_meas = self._settle(q_end, FINE_TOL_RAD, 1.2)
            lag = float(np.max(np.abs(q_meas - q_end)))
            if lag < PRESSED_RAD:
                return 0.0
            self.hold_here()
        return lag

    def _follow(self, waypoints: list[np.ndarray], speed_rad_s: float, tol_rad: float) -> tuple[np.ndarray, float]:
        """50Hz 匀速走过各路径点。落后超过 tol_rad 时停在当前位置。返回 (终点, 落后量；一路正常为 0)。"""
        if not self.moves:
            raise RobotError("只读模式禁止运动")
        q_cur, _ = self.read()
        if not waypoints:
            return q_cur, 0.0
        pts = [q_cur] + [np.asarray(w, dtype=np.float64) for w in waypoints]
        # 按各段最大关节变化量拼接 50Hz 连续采样序列
        dense: list[np.ndarray] = []
        for a, b in zip(pts[:-1], pts[1:]):
            dist = float(np.max(np.abs(b - a)))
            if dist < 1e-4:
                continue
            seg_t = max(0.08, dist / max(0.08, float(speed_rad_s)))
            n = max(4, int(np.ceil(seg_t * HZ)), int(np.ceil(dist / 0.020)))
            for k in range(1, n + 1):
                u = k / n
                dense.append((1.0 - u) * a + u * b)
        self._last_cmd = q_cur.copy()
        t_start = time.monotonic()
        for i, q_cmd in enumerate(dense, start=1):
            self._check_stop()
            self._send_joints(q_cmd)
            q_meas, w = self.read()
            self._keep_squeezing(w)
            lag = float(np.max(np.abs(q_meas - q_cmd)))
            if lag > tol_rad:
                self.hold_here()
                return q_meas, lag
            sleep_s = (t_start + i / HZ) - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
        return pts[-1], 0.0

    def set_gripper(self, width_m: float, *, wait_s: float = 0.8, force_n: float | None = None) -> float:
        """设置夹爪目标开度并等待稳定，返回实测夹爪开度（米）。"""
        if not self.moves:
            raise RobotError("只读模式禁止操作夹爪")
        self._holding = False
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

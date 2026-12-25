"""PiPER 左臂（can_l_follower）独立安全驱动：默认严格只读；执行模式具备进程锁、限速、追踪误差保护与随时急停保持。

底层完全对齐 piper-coffee/coffee/arm/driver.py 与 third_party/robosyn/real_robot/hardware.py。
"""

from __future__ import annotations

import collections
import fcntl
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import THIRD_PARTY_DIR
from .config import ArmRig
from .motion import timed

ROBOSYN_DIR = THIRD_PARTY_DIR / "robosyn"
for _p in (str(ROBOSYN_DIR), str(THIRD_PARTY_DIR)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

HZ = 50.0
TOP_SPEED, TOP_ACCEL = 2.2, 5.0     # 速度调到 100% 时，每个关节最快 2.2 rad/s（126°/s，固件上限 180°/s）、5 rad/s²
MAX_STEP_RAD = 0.055        # 相邻两个控制周期的目标最多差这么多（100% 速度时是 0.044）
DELAY_S = (0.24,) * 3 + (0.32,) * 3       # 手臂总是落后指令，越快、夹的东西越重就落后越久。所以不看落后多少，看每个关节离开"最近这么久的指令走过的范围"多远：
                            # 真机量过（2026-12-24，26 次，空手和夹着东西，最快 2.2 rad/s），没碰到东西时离开不到 0.5°。手腕三个关节带着东西反转时跟得最慢
LOADED = (1.0, 1.0, 1.0, 1.3, 1.3, 1.5)  # 夹着东西时，手腕三个关节慢这么多倍：真机上夹着黑色零件，第 6 关节只有 3.3 rad/s² 的加速度，要求 5 就跟不上
OFF_RAD = 0.07              # 走路时离开这么多（4°），就是被挡住了，马上停
FINE_TOL_RAD = 0.003        # 停稳的判据：误差不到 0.2°
QUIET_RAD, QUIET_S = 0.0005, 0.10            # 或者这么久几乎不动了
APPROACH_TOL_RAD = 0.05     # 伸下去的途中离开这么多（3°），说明手指撞到了东西
PRESSED_RAD = 0.008         # 到了终点还差这么多，说明手指顶在了东西上
BRAKE_S = 0.30              # 中途叫停时，沿着路线用这么久刹住
WAKE_PERCENT = 15           # 从断电趴着的姿势起身时，固件的限速
COAST = 0.6                 # 急停时手臂还落后指令一截，停在这一截的这么多处，不往回弹
GRIP_LAG_M = 0.0015         # 合爪时读数比目标大这么多，说明手指碰到了东西（咖啡程序在这只夹爪上验证过）
SQUEEZE_M, SQUEEZE_S = 0.005, 0.15           # 碰到以后再收这么多，把东西夹紧，等这么久
QUICK_M = 0.006             # 合爪的第一下收到比预计宽度窄这么多
CREEP_MPS = 0.080           # 第一下没碰到东西，再往里收时每秒收这么多（真机手指最快 0.12~0.15）
FINGER_START_S, STALL_S = 0.30, 0.10         # 手指收到指令最晚多久开始动（真机约 0.1 秒，动起来 120~150 mm/s）；动起来以后，这么久不动就是停下了


STOPPED = "已经停住。左臂停在原地不动，可以接着抓，也可以让它回原位"


class RobotError(RuntimeError):
    """硬件通信、报警或安全拦截异常。"""


class OperatorStopped(SystemExit):
    """操作员触发停止/Ctrl-C，手臂已锁定当前位置。"""


def pace(percent: float) -> tuple[float, float]:
    """速度百分比 → 每个关节的最快速度（rad/s）和加速度（rad/s²）。"""
    p = float(np.clip(percent, 10, 100)) / 100.0
    return TOP_SPEED * p, TOP_ACCEL * p


class Moves:
    """真机和仿真共用的动作：不停顿地走一条路线、张合手指、判断还夹着没有。

    手指有没有碰到东西，只看读数跟不跟得上目标，不依赖读数的绝对零点。
    使用者要提供：read() 返回 (关节角, 手指读数)；_tick(q) 发一个控制周期的目标，等到下一个周期，返回新的读数；_check_stop()；hold_here()。
    """

    _grip_target_m: float = 0.095
    _grip_age_s: float = 9.0             # 手指的目标多久没变了
    _holding = False
    _last_cmd: np.ndarray | None = None

    def __init__(self) -> None:
        self.worst_lag = 0.0
        self.trace: list[np.ndarray] = []        # 每个控制周期：指令关节角、实测关节角、手指读数、手指目标

    # ---- 一个控制周期 ----
    def _step(self, q: np.ndarray) -> tuple[np.ndarray, float]:
        self._check_stop()
        q_meas, w = self._tick(q)
        self._grip_age_s += 1.0 / HZ
        if self._holding and w - self._grip_target_m < SQUEEZE_M - GRIP_LAG_M:
            # 物体在手里转动、变窄了几毫米：目标跟着往里收，否则手指停在旧目标上，夹紧力就没了
            self._grip_target_m = max(0.0, w - SQUEEZE_M)
        self.trace.append(np.concatenate([q, q_meas, [w, self._grip_target_m]]).astype(np.float32))
        return q_meas, w

    def now(self) -> float:
        """现在几点（秒）。仿真里是仿真的时间。"""
        return time.monotonic()

    def target(self) -> np.ndarray:
        """手臂现在该停在哪：上一次的指令；没有就是实测的位置。"""
        return self._last_cmd.copy() if self._last_cmd is not None else self.read()[0]

    # ---- 手臂 ----
    def glide(self, path: np.ndarray, speed: float | np.ndarray, accel: float, *, during: Callable[[float, float, float], object] | None = None, tol_rad: float = OFF_RAD, weight: tuple[float, ...] | float = 1.0) -> float:
        """从现在的位置不停顿地走完 path（密集的关节路径点）。返回 0；被挡住、落后太多时停在原地，返回落后多少（rad）。

        during(走了几秒, 手指读数, 还剩几秒)：每个控制周期叫一次，用来在路上张合手指、提前拍照。它返回 True，就沿着路线刹停。
        """
        path, here = np.asarray(path, dtype=np.float64), self.target()
        if float(np.abs(path[0] - here).max()) > 1e-4:
            path = np.vstack([here, path])
        motion = timed(path, speed if np.ndim(speed) == 0 or len(speed) == len(path) else np.r_[speed[0], speed], accel, weight=weight)
        t, rate, stop = 0.0, 1.0, False
        n = [round(s * HZ) + 1 for s in DELAY_S]
        asked = collections.deque([here] * max(n), maxlen=max(n))        # 最近的指令
        while t < motion.seconds - 1e-6 and rate > 0.0:
            rate = max(0.0, rate - 1.0 / HZ / BRAKE_S) if stop else 1.0
            t = min(t + rate / HZ, motion.seconds)
            q = motion.at(t)
            q_meas, w = self._step(q)
            asked.append(q)
            lag, band = float(np.abs(q_meas - q).max()), np.array(asked)
            self.worst_lag = max(self.worst_lag, lag)
            if max(max(band[-k:, j].min() - q_meas[j], q_meas[j] - band[-k:, j].max()) for j, k in enumerate(n)) > tol_rad:
                self.hold_here()
                return lag
            if during is not None and during(t, w, motion.seconds - t):
                stop = True
        return 0.0

    def move(self, path: np.ndarray, speed: float | np.ndarray, accel: float, *, during: Callable[[float, float, float], object] | None = None, label: str = "", weight: tuple[float, ...] | float = 1.0) -> None:
        """同 glide，被挡住就报错。"""
        lag = self.glide(path, speed, accel, during=during, weight=weight)
        if lag:
            raise RobotError(f"左臂可能碰到了东西。已经停住，看看它碰着什么，拿开以后点「左臂回原位」（{label or '移动'}的时候差了 {np.degrees(lag):.0f}°）")

    def settle(self, tol_rad: float = FINE_TOL_RAD, timeout_s: float = 1.2) -> float:
        """等手臂停稳：误差小于 tol_rad，或者不再动了。返回最后的误差（rad）。"""
        q, last, quiet, off = self.target(), None, 0.0, np.inf
        for _ in range(int(timeout_s * HZ)):
            q_meas, _ = self._step(q)
            off = float(np.abs(q_meas - q).max())
            quiet = quiet + 1.0 / HZ if last is not None and float(np.abs(q_meas - last).max()) < QUIET_RAD else 0.0
            last = q_meas
            if off < tol_rad or quiet >= QUIET_S:
                break
        return off

    def approach(self, path: np.ndarray, speed: float | np.ndarray, accel: float) -> float:
        """直线伸到抓取点。手指被顶住时不硬推：停在原地、卸掉压力。返回离抓取点还差多少（rad），走到了返回 0。"""
        lag = self.glide(path, speed, accel, tol_rad=APPROACH_TOL_RAD)
        if not lag:
            lag = self.settle()
            if lag < PRESSED_RAD:
                return 0.0
            self.hold_here()
        return lag

    def rest(self, seconds: float) -> None:
        """停在原地等一会儿，手指照样按目标张合。"""
        q = self.target()
        for _ in range(max(1, round(seconds * HZ))):
            self._step(q)

    # ---- 手指 ----
    def fingers(self, width_m: float) -> None:
        """给手指一个新目标，不等它到。手臂在走的时候也能用。"""
        self._holding = False
        target = float(np.clip(width_m, 0.0, 0.098))
        if abs(target - self._grip_target_m) > 1e-5:
            self._grip_age_s = 0.0
        self._grip_target_m = target         # 差得再少也照办：停在离 0 差一丝的地方，“收到底了没有”就永远等不到

    def blocked(self, seen: list[float]) -> bool | None:
        """往里收的手指怎么样了。seen: 从开始收到现在的每个读数。收到目标了是 False；没到就停了、有东西挡着是 True；还在动是 None。"""
        w, n = seen[-1], round(STALL_S * HZ)
        if w - self._grip_target_m < GRIP_LAG_M:
            return False
        started = seen[0] - w > 0.001 or self._grip_age_s > FINGER_START_S
        return True if started and len(seen) > n and seen[-1 - n] - w < 0.0003 else None

    def _wait_fingers(self, timeout_s: float = 2.5) -> tuple[float, bool]:
        """等手指收到目标，或者停下来。返回 (读数, 是否没到目标就停了)，后者说明有东西挡着。"""
        q, seen = self.target(), [self.read()[1]]
        for _ in range(int(timeout_s * HZ)):
            stopped = self.blocked(seen)
            if stopped is not None:
                return seen[-1], stopped
            seen.append(self._step(q)[1])
        return seen[-1], True

    def _creep(self) -> tuple[float, bool]:
        """匀速往里收，直到被挡住或者收到底。返回同 _wait_fingers。"""
        q, seen, n = self.target(), [self.read()[1]], round(STALL_S * HZ)
        while True:
            self.fingers(max(0.0, self._grip_target_m - CREEP_MPS / HZ))
            seen.append(self._step(q)[1])
            w = seen[-1]
            if self._grip_target_m <= 0.0 and w < GRIP_LAG_M:
                return w, False
            started = seen[0] - w > 0.001 or len(seen) > FINGER_START_S * HZ
            if started and len(seen) > n and seen[-1 - n] - w < 0.0003:
                return w, True

    def spread(self, width_m: float, *, enough_m: float | None = None, timeout_s: float = 1.2) -> float:
        """张开手指，张到 enough_m（默认是目标）就返回读数。"""
        self.fingers(width_m)
        enough = min(width_m if enough_m is None else enough_m, self._grip_target_m) - GRIP_LAG_M
        q, w = self.target(), self.read()[1]
        for _ in range(int(timeout_s * HZ)):
            if w >= enough:
                break
            _, w = self._step(q)
        return w

    def squeeze(self, touched_m: float) -> None:
        """以手指现在的读数为准再收一点，把东西夹紧，之后搬运时一直保持。"""
        self.fingers(max(0.0, touched_m - SQUEEZE_M))
        self.rest(SQUEEZE_S)
        self._holding = True

    def close_on_object(self, width_m: float) -> float | None:
        """第一下快速收到比物体略窄，两根手指几乎同时碰到它；没碰到再慢慢收，直到手指被挡住，然后夹紧。

        不能从宽处慢慢收：先碰到的那根手指会把又高又窄的东西推倒。返回碰到时的读数；收到底都没碰到返回 None。
        """
        self.fingers(min(self._grip_target_m, max(0.0, width_m - QUICK_M)))
        w, blocked = self._wait_fingers()
        if not blocked:
            w, blocked = self._creep()
        if not blocked:
            return None
        self.squeeze(w)
        return w

    def still_holding(self) -> bool:
        """物体还在不在手里。手指已经收到目标时再往里收：一直收到底都没被挡住，说明手里空了。"""
        moved, holding = False, self._holding
        while True:
            w, blocked = self._wait_fingers()
            if blocked:
                if moved:
                    self.squeeze(w)
                self._holding = holding or moved
                return True
            if self._grip_target_m <= 0.0:
                self._holding = False
                return False
            self.fingers(self._grip_target_m - 0.004)
            moved = True


def _lock_channel(channel: str) -> int:
    path = Path(f"/tmp/piper-anygrasp-{channel}.lock")
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(fd)
        raise RobotError(f"左臂正被另一个程序用着。先停掉那个程序，再点一次（{path}）") from exc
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


_firmware: dict[str, str] = {}         # 每条 CAN 通道上固件的型号：查过一次就记住，下次连接快一秒多


class SafeLeftArm(Moves):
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

        super().__init__()
        self.rig = rig
        self.moves = moves
        self.speed_percent = int(np.clip(1.4 * speed_percent + 10, 10, 100))       # 给固件的限速，比我们发的目标快一截，才跟得紧
        self.grip_force_n = float(np.clip(grip_force_n, 0.5, 3.0))
        self._lock_fd = _lock_channel(rig.channel) if moves else None
        self._due = 0.0
        self._stop_flag = False
        self._stop_event = stop_event
        self._prev_sigint = None
        self._arm = None

        self._safety = conversions.SafetyFilter(
            max_joint_step_rad=MAX_STEP_RAD,
            joint_limit_margin_rad=0.012,
            joint_limits_rad=rig.reading_limits,
        )

        def _connect():
            arm = hardware.PiperArm(
                hardware.ArmConfig(
                    channel=rig.channel,
                    firmware=_firmware.get(rig.channel, "auto"),
                    interface="socketcan",
                    calibration=conversions.ArmCalibration(signs=tuple(rig.joint_signs), offsets_rad=tuple(rig.joint_offsets_rad)),
                ),
                send_commands=False,             # 接管的时候才打开，见 _take_over
                speed_percent=self.speed_percent,
                gripper_force_n=self.grip_force_n,
                gripper_max_mm=100.0,
            )
            _firmware[rig.channel] = arm.firmware_profile
            return arm

        try:
            self._arm = _connect()
            hardware._wait_for(lambda: _raw_joints(self._arm._robot), f"{rig.channel} 关节反馈", 3.0)
            time.sleep(hardware.JOINT_FRAMES_S)
            if moves:
                if threading.current_thread() is threading.main_thread():
                    self._prev_sigint = signal.getsignal(signal.SIGINT)
                    signal.signal(signal.SIGINT, self._on_sigint)
                self._take_over()
        except (OperatorStopped, RobotError):
            self.close()
            raise
        except Exception as exc:
            self.close()
            raise RobotError(f"左臂连不上。检查左臂的电源和 CAN 线，再点一次（{rig.channel}：{exc}）") from exc

    def _take_over(self) -> None:
        """接管手臂。先把目标定在它现在的位置，再给电机上电，它就不会往以前的目标跑。

        断电趴着的时候，关节 2、3 被自重压在限位外面一两度：目标定在限位里面一点，先慢慢抬过去，到了再恢复正常速度。
        """
        from real_robot import hardware

        arm, robot = self._arm, self._arm._robot
        q, w = arm.read()
        try:
            goal = self.rig.inside(q)
        except ValueError as exc:
            raise RobotError(str(exc)) from exc
        sagged = float(np.abs(goal - q).max()) > 0.002
        self._grip_target_m = float(np.clip(w if np.isfinite(w) else 0.095, 0.0, 0.098))
        now = robot.get_arm_status()
        if now is not None and int(getattr(now.msg, "teach_status", 0)) == 1:
            raise RobotError("左臂在拖动示教。按一下手臂上的示教按钮退出，再开始")
        if self._is_stopped():
            raise OperatorStopped("已经取消。左臂没有动")
        arm._send_commands = True
        robot.set_speed_percent(WAKE_PERCENT if sagged else self.speed_percent)
        arm.command(goal, self._grip_target_m, self._safety)
        for _ in range(15):                            # 示教刚结束时，控制器要一会儿才听我们的
            now = robot.get_arm_status()
            if now is None or int(now.msg.ctrl_mode) not in hardware.IGNORING_CTRL_MODES:
                break
            time.sleep(0.1)
            arm.command(goal, self._grip_target_m, self._safety)
        else:
            raise RobotError("左臂还在示教模式，不听指令。按一下手臂上的示教按钮；还不行就扶住它，断电再上电")
        try:
            hardware._wait_for(lambda: True if robot.enable() else None, "左臂上电", 5.0)
        except RuntimeError as exc:
            raise RobotError("左臂的电机上不了电。检查左臂电源和急停，或者断电再上电") from exc
        arm._enable_gripper()
        self._last_cmd = goal.copy()
        for _ in range(5):
            self._tick(goal)
        if sagged:
            for _ in range(round(3.0 * HZ)):
                self._check_stop()
                if float(np.abs(self._tick(goal)[0] - goal).max()) < 0.01:
                    break
            else:
                raise RobotError("左臂抬不起来。看看它是不是被压住了，或者断电再上电")
            robot.set_speed_percent(self.speed_percent)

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
            return np.asarray(q, dtype=np.float64), float(w)
        raw = _raw_joints(self._arm._robot, 0.5)
        if raw is None:
            raise RobotError(f"左臂断线了。检查左臂的电源和 CAN 线（{self.rig.channel} 有 0.5 秒没有新的关节角）")
        try:
            w = float(self._arm.read()[1])
        except Exception:
            w = float("nan")
        return self.rig.raw_to_model(np.asarray(raw, dtype=np.float64)), w

    def _tick(self, q: np.ndarray) -> tuple[np.ndarray, float]:
        """发一次关节和手指的目标，等到下一个控制周期再读。慢了就顺延，不追赶，免得目标跳得太快。"""
        self._send_joints(q)
        now = time.monotonic()
        self._due = max(self._due + 1.0 / HZ, now)
        if self._due - now > 1.5 / HZ:
            self._due = now + 1.0 / HZ
        time.sleep(self._due - now)
        return self.read()

    def _send_joints(self, q_model: np.ndarray) -> None:
        if not self.moves:
            raise RobotError("当前为只读模式，禁止下发关节指令")
        assert self._arm is not None
        q_arr = np.asarray(q_model, dtype=np.float64)
        prev = self._last_cmd if self._last_cmd is not None else self.read()[0]
        limited, largest = self._safety.limit_step(q_arr, prev)
        if largest > MAX_STEP_RAD + 1e-6:
            raise RobotError(f"动作太猛，已经拦下。点「左臂回原位」，再重新开始（一步 {largest:.3f} rad，上限 {MAX_STEP_RAD} rad）")
        self._arm.command(limited, self._grip_target_m, self._safety)
        self._last_cmd = limited.copy()

    def hold_here(self, coasting: bool = False) -> None:
        """停在现在的位置。coasting: 手臂正走着、没被挡住，它收到指令前还会往前滑一点，就停在滑到的地方，免得冲过头再弹回来。"""
        if not self.moves or self._arm is None:
            return
        try:
            q = self.read()[0]
            if coasting and self._last_cmd is not None:
                q = q + COAST * (self._last_cmd - q)
            self._arm.command(q, self._grip_target_m, self._safety)
            self._last_cmd = q
        except Exception:
            pass

    def _check_stop(self) -> None:
        if self._is_stopped():
            self.hold_here(coasting=True)
            raise OperatorStopped(STOPPED)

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
                    self.hold_here(coasting=True)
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

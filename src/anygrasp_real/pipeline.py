"""抓取主流程，网页控制台、命令行和离线仿真共用：像流水线一样一个接一个地抓。

拍照认一遍全部物体 → 抓第一个。手臂在动的时候，后台已经在算下一个 → 在篮子上方松手，同时拍一张和原来的比：
刚抓的不在了、下一个没动过，就直接去抓下一个，不回原位。没抓到、有东西被碰动、木板上多了东西，才转开手臂重新认一遍。
伸过去的路上、停在物体上方时各看一眼：物体还在不在原处，夹爪偏了多少。有人把它拿走、挪开了，就不伸下去，重新认；人手还在木板上方，就停着等。
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ContextManager, Protocol

import cv2
import numpy as np

from .brain import TRIES_PER_OBJECT, Glance, Next, Stage
from .cameras import TOP_CAMERAS, CameraView, save_snapshot
from .changes import WIDE_PX, arm_pixels, slid, unmoving
from .collision import Cloud, CollisionChecker
from .config import BenchConfig, apply
from .gripper_view import USUAL_M, GripperView, toward_cameras
from .kinematics import TIP_Z_M, PiperKinematics
from .mind import Later
from .motion import rounded, timed
from .perception import surroundings
from .planner import PickToBasketPlanner, PlannedPickAndPlace
from .robot_left import HZ, LOADED, STOPPED, OperatorStopped, RobotError, pace
from .segment import SensingError, check_light, polygon_mask, roi_polygon

AT_POSE_RAD = 0.08              # 离停靠位、拍照位这么近就算在那里
FINGER_X_M = (-0.011, 0.011)    # 指尖的两条棱（link6 的 X 方向）
TOUCH_DOWN_M = 0.001            # 计划里指尖离板面不到这么高，就是要贴着板面抓
ON_BOARD_M = 0.012              # 手指被顶住时指尖离板面不到这么高，顶着的就是木板
EMPTY_M = 0.008                 # 合到底时的读数小于这么多，手里可能是空的（空手合到底见过 0~4.5 mm），也可能是夹扁了的软东西（见过 2~8 mm）
SOFT_M = 0.003                  # 在这两个数中间的，由松手时的照片说了算；比这还小的，重新认一遍
SLIP_M, SLIP_MPS = 0.012, 0.020 # 搬的时候手指比刚夹住时又窄了这么多，而且收得这么快：东西正在滑出去
DOUBT_M = 0.006                 # 到了篮子上方，手指窄了这么多，就再合一下，确认手里还有没有东西
INSIDE_M = 0.015                # 半路滑掉的东西，估计的落点在篮口里面、离边至少这么远，就是掉进竹篮了
TURN_BACK = 0.35                # 路走了不到这么多就掉了，不用再去篮子，直接回去重新看
APPROACH_MPS = 0.16             # 速度 100% 时，伸下去的指尖最快这么快
RELEASE_M, FREE_M = 0.024, 0.009       # 松手时比夹着张开这么多；张开到这么多，东西就算松开了
LOOSE_M = 0.010                 # 夹扁的软东西一松就弹回原来那么宽，要比它本来的宽度再张开这么多，不然还卡在手指中间，会被带走
STEADY_RAD = 0.01               # 离目标不到这么多（0.6°，手上约 5 mm），拍的照片就不糊，也对得上读到的关节角
ASIDE = 0.35                    # 停在竹篮上方时，手臂挡住木板的不到这么多，就原地重新认，不用转开
SHADED = 0.003                  # 手臂挡住了木板的这么多，就算有地方没看到
MAY_HOLD = "夹爪里可能还夹着东西。先点「左臂回原位」，用手接住，再点「松开夹爪」"
FULL_FRAMES, QUICK_FRAMES = 6, 2       # 认物体的照片用几帧深度取中值；只是看一眼用几帧
DOUBTS = 3                      # 连着这么多次说东西不在原处，就不信照片了，抓一下试试
HAND_WAIT_S = 30.0              # 人手一直在木板上方，最多等这么久
HAND_STILL = 3                  # 像手的那一片连着这么多眼一动不动，就不是手，是有人放了东西，或者东西挪了地方
COVERED, AHEAD_S = 0.5, 0.12    # 手臂挡住物体这么多，就看不清它了；路上那张照片，在这之前这么久拍
BLUR_PX = 25                    # 手臂在动，画面里它的位置只能估个大概，周围多留这么宽


class Arm(Protocol):
    """执行时用到的手臂接口：真机是 SafeLeftArm，仿真是 tools/simkit.py 的 SimArm，动作都写在 robot_left.Moves 里。"""

    worst_lag: float
    trace: list[np.ndarray]

    def now(self) -> float: ...
    def read(self) -> tuple[np.ndarray, float]: ...
    def target(self) -> np.ndarray: ...
    def move(self, path: np.ndarray, speed: Any, accel: float, *, during: Any = None, label: str = "") -> None: ...
    def approach(self, path: np.ndarray, speed: Any, accel: float) -> float: ...
    def settle(self, tol_rad: float = ..., timeout_s: float = ...) -> float: ...
    def rest(self, seconds: float) -> None: ...
    def hold_here(self) -> None: ...
    def fingers(self, width_m: float) -> None: ...
    def spread(self, width_m: float, *, enough_m: float | None = None, timeout_s: float = ...) -> float: ...
    def blocked(self, seen: list[float]) -> bool | None: ...
    def close_on_object(self, width_m: float) -> float | None: ...
    def squeeze(self, touched_m: float) -> None: ...
    def still_holding(self) -> bool: ...


@dataclasses.dataclass
class Got:
    """抓了一次的经过。"""

    carried: bool                      # 手指的读数显示物体一直夹到了松手为止
    note: str
    touched_m: float | None = None     # 碰到物体时手指的读数
    at_basket: bool = False            # 现在停在篮子上方松手的地方
    sure: bool = True                  # 手指合得太拢时，读数分不出手里有没有东西：重新认一遍才算数
    glance: Glance | None = None       # 松手时看的那一眼
    following: Next | None = None      # 提前算好的下一个
    away: bool = False                 # 伸下去之前就发现东西已经不在原处：没有真的抓


@dataclasses.dataclass
class Result:
    placed: int = 0                    # 放进竹篮的
    attempts: int = 0                  # 一共抓了几次
    lost: int = 0                      # 离开了木板，但不确定在不在竹篮里
    looks: int = 0                     # 认了几遍木板
    left: list[str] = dataclasses.field(default_factory=list)       # 还在木板上的物体，以及为什么没抓
    message: str = ""
    seconds: float = 0.0               # 平均几秒一个


@dataclasses.dataclass
class WayOut:
    """手臂没停在原位、也没停在拍照位：从现在的地方怎么过去。"""

    q: np.ndarray                      # 现在的关节角（已经挪回限位里面）
    width_m: float
    keep: bool                         # 手里可能夹着东西，不能松手
    open_m: float                      # 路上手指张开多少
    route: list[np.ndarray]            # 依次经过的关节角，最后一个是要去的地方


class Shake:
    """松手以后，手臂离开篮子的路上合一下手指：合不拢，就是还有东西挂在上面。合得拢就张开到下一个要的宽度。"""

    def __init__(self, arm: Arm, held_m: float, width_m: float, t_out: float) -> None:
        """held_m: 刚松开的东西夹着时手指的读数，没夹过东西是 0。t_out: 走多久以后手指已经离开篮子。"""
        self.arm, self.held_m, self.width_m, self.t_out = arm, held_m, width_m, t_out
        self.seen: list[float] | None = None
        self.stuck: bool | None = None

    def __call__(self, t: float, w: float, left: float = 0.0) -> bool:
        if self.stuck is None and self.seen is None and t >= self.t_out:
            self.arm.fingers(max(0.0, self.held_m - FREE_M))
            self.seen = []
        if self.stuck is None and self.seen is not None:
            self.seen.append(w)
            self.stuck = False if w < EMPTY_M else self.arm.blocked(self.seen)
            if self.stuck is False:
                self.arm.fingers(self.width_m)
        return bool(self.stuck)

    def finish(self) -> bool:
        """路太短，到了还没合完：站着合完。返回有没有东西挂着。"""
        self.t_out = 0.0
        while self.stuck is None:
            self(0.0, self.arm.read()[1])
            self.arm.rest(0.02)
        return self.stuck


class Glimpse:
    """手臂伸过去的路上，趁它还没挡住要抓的东西，拍一张看看还在不在：停到上方以后，多半就看不见了。

    只是多看一眼：拍不成、算出错，都当没看见，手臂照样走。
    """

    def __init__(self, pipe: "PickPipeline", arm: Arm, plan: PlannedPickAndPlace, path: np.ndarray) -> None:
        self.pipe, self.arm, self.plan = pipe, arm, plan
        self.when = pipe._eyes.submit(pipe._before_covered, plan, path)
        self.q: np.ndarray | None = None
        self.photo: Later | None = None
        self.seen: Any = None

    def __call__(self, t: float, w: float, left: float) -> None:
        """每个控制周期叫一次，到时候了就拍，拍好了就交给后台去比。"""
        if self.photo is None:
            if self.when.done() and t >= self._or(self.when, float("inf")):
                self.q, self.photo = self.arm.read()[0], self.pipe.snap(1)
        elif self.seen is None and self.photo.done():
            self.seen = self.pipe._eyes.submit(self.pipe._seen_moving, self.photo, self.q, self.arm.read()[0], w, self.plan)

    def result(self) -> tuple[str, np.ndarray]:
        if self.seen is None and self.photo is not None:
            self.pipe._eyes.submit(self.photo.result)          # 到了还没拍好：不等了，取走就是
        return self._or(self.seen, ("hidden", np.zeros(3)))

    @staticmethod
    def _or(later: Any, otherwise: Any) -> Any:
        try:
            return later.result() if later is not None else otherwise
        except Exception:
            return otherwise


class PickPipeline:
    def __init__(
        self,
        cfg: BenchConfig,
        *,
        snap: Callable[[int], Later],
        mind: Any,
        read_pose: Callable[[], tuple[np.ndarray, float]],
        open_arm: Callable[[int], ContextManager[Arm]] | None = None,
        new_run_dir: Callable[[], Path],
        log: Callable[[str], None] = print,
        step: Callable[[str, str], None] = lambda key, status: None,
        publish: Callable[..., None] = lambda **info: None,
        stopped: Callable[[], bool] = lambda: False,
        enough: Callable[[], bool] = lambda: False,
        save_photos: bool = True,
    ) -> None:
        """snap(几帧): 从现在起拍一张，返回以后才有的照片。mind: 见 mind.py。stopped: 要不要立刻停；enough: 要不要抓完手上这个就停。"""
        self.cfg = cfg = dataclasses.replace(cfg)        # 自己留一份：木板挪了地方，改的是这份
        self.board = (0.0, 0.0, 0.0)                     # 木板比标定时挪了多少，每认一次更新
        self.kin = PiperKinematics(cfg.left_arm)
        self.checker = CollisionChecker(cfg, self.kin)
        self.planner = PickToBasketPlanner(cfg, self.kin, self.checker)
        self.gripper_view = GripperView(cfg, self.kin, self.checker.camera_body)
        self.snap, self.mind, self.read_pose, self.open_arm, self.new_run_dir = snap, mind, read_pose, open_arm, new_run_dir
        self.log, self.step, self.publish, self.stopped, self.enough = log, step, publish, stopped, enough
        self.save_photos = save_photos
        self._saver = ThreadPoolExecutor(1, thread_name_prefix="save")
        self._eyes = ThreadPoolExecutor(1, thread_name_prefix="look")
        self._stage: Stage | None = None                 # 最近一次认出来的，伸下去之前拿来比
        self._doubts = 0                                 # 连着几次看着东西不在原处
        self._rise: np.ndarray | None = None             # 上一眼里比原来高出多少：看人手还在不在动
        self.speed, self.accel, self.share = *pace(50), 0.5
        self.lift_m = 0.0                # 指尖实际比关节角算出来的高多少，轻点木板量的，见 touch.py
        self._marks: list[tuple[str, float]] = []        # 这一次抓取里，每一步是什么时候做完的

    # ---------------------------------------------------------------- 等结果
    def _check_stop(self) -> None:
        if self.stopped():
            raise OperatorStopped(STOPPED)

    def _wait(self, later: Later, arm: Arm | None = None) -> Any:
        """等一个结果；手臂连着的话，边等边让它停在原地。"""
        while not later.done():
            self._check_stop()
            if arm is not None:
                arm.rest(0.02)
            else:
                time.sleep(0.01)
        return later.result()

    def _save(self, fn: Callable[..., Any], *args: Any, **kw: Any) -> None:
        """存盘放到后台去做，不耽误手臂。"""
        if self.save_photos:
            self._saver.submit(fn, *args, **kw)

    # ---------------------------------------------------------------- 认物体
    def see(self, arm: Arm | None = None, *, prompt: str = "", use_sam: bool = True, tried: tuple[int, bool | None] | None = None, idle: bool = False, at_basket: bool = False) -> Stage:
        """拍照，认出木板上的全部物体。画面不可靠时重拍一次，再不行就抛 SensingError。at_basket: 手还停在竹篮上方，不转开。"""
        for last in (False, True):
            self._check_stop()
            self.step("capture", "running")
            q, opening = arm.read() if arm is not None else self.read_pose()
            views = self._wait(self.snap(FULL_FRAMES), arm)
            run_dir = self.new_run_dir()
            self._save(save_snapshot, views, run_dir / "snapshot")
            self.step("capture", "done")
            self.step("perceive", "running")
            try:
                stage: Stage = self._wait(self.mind.ask("see", views, q, opening, prompt=prompt, use_sam=use_sam, tried=tried, idle=idle, at_basket=at_basket), arm)
                break
            except SensingError as exc:
                self.step("perceive", "error")
                if last:
                    raise
                self.log(f"这张照片不可靠，重拍一次：{exc}")
                self._wait_a_bit(arm, 0.5)
        if stage.board != self.board:
            (dx, dy, turn), was = stage.board, self.board
            self.board = stage.board
            self.cfg.place_board(dx, dy, turn)
            if np.hypot(dx - was[0], dy - was[1]) > 0.01 or abs(turn - was[2]) > np.radians(2.0):
                self.log(f"木板比标定时挪了 {np.hypot(dx, dy) * 100:.0f} 厘米、转了 {abs(np.degrees(turn)):.0f}°，按现在的位置找东西。" if any(stage.board) else "木板回到标定时的位置了。")
        self._stage = stage
        there = [o for o in stage.objects if o["state"] == "free"]
        self.log(f"识别完成（{stage.info['seconds']:.1f}s），木板上：{'、'.join(o['name'] for o in there) or '没有可抓的物体'}。")
        for o in stage.objects:
            if o["state"] == "cant":
                self.log(f"看得到但抓不了：{o['name']}，{o['why']}")
        self.publish(stage=stage, run_id=run_dir.name, photo=views["cam_high"].rgb_bgr)
        self.step("perceive", "done")
        return stage

    @staticmethod
    def _wait_a_bit(arm: Arm | None, seconds: float) -> None:
        if arm is not None:
            arm.rest(seconds)
        else:
            time.sleep(seconds)

    def preview(self, *, prompt: str = "", use_sam: bool = True, picks: list[int] | None = None) -> tuple[Stage, Next]:
        """只拍照、认物体、规划，不动手臂。抓的时候总是先转到拍照位再出发，所以从那里开始算。"""
        stage = self.see(prompt=prompt, use_sam=use_sam, idle=True)
        self.step("grasp", "running")
        nxt: Next = self._wait(self.mind.ask("next", [self.cfg.left_arm.look], picks))
        self._show(nxt, self.new_run_dir())
        self.step("grasp", "done" if nxt.plan is not None else "error")
        self.step("plan", "done" if nxt.plan is not None else "error")
        return stage, nxt

    def _show(self, nxt: Next, run_dir: Path) -> Later:
        """把计划交给网页，示意图在后台画。"""
        self.publish(plan_summary=nxt.summary if nxt.plan is not None else None, why=nxt.why, notes=nxt.notes, overview=run_dir / "overview.png")
        return self.mind.ask("draw", nxt.plan, run_dir, nxt.summary)

    # ---------------------------------------------------------------- 到拍照位、停靠位
    def _near(self, q: np.ndarray, pose: np.ndarray) -> bool:
        return float(np.abs(q - pose).max()) < AT_POSE_RAD

    def _to_look(self, arm: Arm, plan: PlannedPickAndPlace | None = None, got: Got | None = None) -> None:
        """转到拍照位，相机能看到整块木板。plan、got: 刚抓的那一次，说明手臂现在在哪。"""
        look, here = self.cfg.left_arm.look, arm.target()
        open_all = float(self.cfg.safety["gripper_open_m"])
        if self._near(here, look):
            return
        self.step("park", "running")
        if plan is not None and got is not None and got.at_basket:
            self._swing(arm, [here, plan.above_basket, look], [plan.home_corner], open_all, got.touched_m if got.carried else 0.0, back_to_drop=True)
        elif self._near(here, self.cfg.left_arm.park):
            ok, why, _ = self.checker.check_segment(here, look, open_all)
            if not ok:
                raise RobotError(f"左臂转过去的路被挡住了。把它旁边的东西挪开，再点一次（{why}）")
            arm.fingers(open_all)
            arm.move(np.array([here, look]), self.speed, self.accel, label="转到拍照位")
        elif plan is not None:              # 停在木板上方：现找一条路提起来再转过去
            route = self.planner.way_home(here, arm.read()[1], look, plan.surroundings) or self._way_back(here, look, plan)
            if route is None:
                raise RobotError("左臂退不出来了。点「左臂回原位」，它会换一条路再试")
            self._swing(arm, [here, *route], [0.02] * (len(route) - 1), open_all, 0.0, clear_at=len(route) - 1)
        else:
            raise RobotError("左臂不在原位。先点「左臂回原位」")
        arm.settle()
        self.step("park", "done")

    def _way_back(self, here: np.ndarray, look: np.ndarray, plan: PlannedPickAndPlace) -> list[np.ndarray] | None:
        """周围太挤、直着提不出来时：走规划时查过的路。还停在物体上方就原路退回去；已经在搬运的路上就接着走到竹篮上方，再转回拍照位。"""
        if self._near(here, plan.go[-1]):
            back = [np.asarray(q) for q in plan.go[-2::-1]]
            if self._near(back[-1], look):
                return back
            return [*back[:-1], look] if len(back) > 1 else None         # 从上一个松手的地方来的：退到竹篮上方为止，不用再伸进竹篮
        on_way = plan.way_to_basket
        path = rounded(on_way, plan.way_corners)
        k = int(np.argmin(np.abs(path - here).max(1)))
        if float(np.abs(path[k] - here).max()) > 0.05:
            return None
        rest = [q for q in on_way[1:-1] if int(np.argmin(np.abs(path - q).max(1))) > k]
        return [*rest, look] if rest else None

    def _swing(self, arm: Arm, points: list[np.ndarray], corners: list[float], width_m: float, held_m: float | None, *, clear_at: int = 1, back_to_drop: bool = False,
               watch: Callable[[float, float, float], None] = lambda t, w, left: None) -> None:
        """沿折线走，路上确认没有东西挂在手指上，再张开到 width_m。watch: 路上每个控制周期叫一次。

        held_m: 刚松开的东西夹着时手指的读数，0 是没夹过东西；None 是不用确认。走过第 clear_at 个点、手指周围空了以后合一下，合不拢就是还挂着。
                夹扁到只剩几毫米的，合一下也看不出来，直接张开。
        back_to_drop: 挂着的话退回起点再松一次；不能退就停下来等人拿掉。
        """
        path = rounded(points, corners)
        if held_m is None or 0.0 < held_m < EMPTY_M:
            arm.fingers(width_m)
            arm.move(path, self.speed, self.accel, during=watch)
            return
        t_out = timed(path, self.speed, self.accel).when(int(np.argmin(np.abs(path - points[clear_at]).max(1))))
        for _ in range(3):
            shake = Shake(arm, held_m, width_m, t_out)
            arm.move(path, self.speed, self.accel, during=lambda *now: (watch(*now), shake(*now))[1])
            if not shake.finish():
                return
            if not back_to_drop:
                raise RobotError("有东西挂在夹爪上。把它拿下来，再点「左臂回原位」")
            self.log("松手以后夹爪合不拢，东西还挂在手指上，回去再放一次。")
            here = int(np.argmin(np.abs(path - arm.target()).max(1)))
            arm.move(path[here::-1], self.speed, self.accel, label="回到篮子上方")
            arm.spread(float(self.cfg.safety["gripper_open_m"]))
            arm.rest(0.2)
        raise RobotError("东西挂在夹爪上掉不下来。左臂停在竹篮上方，把东西拿下来，再点「左臂回原位」")

    def park(self, speed_percent: int = 25) -> bool:
        """从任何地方回停靠位，急停之后也用它。返回手里是不是可能还夹着东西：那样就不松手，等人接住，再叫一次才张开。"""
        out = self._way_out(self.cfg.left_arm.park)
        with self.open_arm(speed_percent) as arm:
            self._go_out(arm, out, min(speed_percent, 50), "回原位")
            if out.keep:
                self.log("⚠️ 手里可能还夹着东西，所以没有松手。用手接住，再点「松开夹爪」。")
            else:
                arm.spread(float(self.cfg.safety["gripper_open_m"]))
            arm.settle()
        return out.keep

    def _way_out(self, goal: np.ndarray) -> WayOut:
        """从现在的地方去 goal 怎么走。能直接转过去就直接转；离东西太近就先直着提起来，再转过去。

        手停在板面附近或篮子里就先松手；停在半空、手指没全张开时可能还夹着东西，就一直夹着。
        """
        rig, open_all = self.cfg.left_arm, float(self.cfg.safety["gripper_open_m"])
        read, width = self.read_pose()
        try:
            q = rig.inside(read)
        except ValueError as exc:
            raise RobotError(str(exc)) from exc
        keep = self.may_hold(q, width)
        out = WayOut(q, width, keep, width if keep else min(open_all, width + 0.030), [goal])
        if self._near(q, rig.park) or self._near(q, rig.look):
            return out
        around, real = self._surroundings(read, width)
        cloud = Cloud(around)
        if real and all(self.checker.check_segment(q, goal, w, step_rad=0.03, cloud=cloud)[0] for w in {width, out.open_m}):
            return out
        tip = self._tip(q)
        route = self.planner.way_home(q, out.open_m, goal, around[np.linalg.norm(around - tip, axis=1) > 0.10])
        if route is None:
            raise RobotError("没找到安全的路线。扶住左臂，用示教模式把它挪到木板上方空旷的地方，再点一次")
        out.route = route
        return out

    def may_hold(self, q: np.ndarray, width: float) -> bool:
        """手停在半空、手指又没全张开：里面可能还夹着东西。在原位、趴着、在篮子里、贴着板面时不算。"""
        rig, b = self.cfg.left_arm, self.cfg.basket
        if width >= float(self.cfg.safety["gripper_open_m"]) - 0.008 or self._near(q, rig.park) or rig.folded(q):
            return False
        tip = self._tip(q)
        in_basket = float(np.linalg.norm(tip[:2] - b["center_xy_m"])) < float(b["radius_m"]) and tip[2] < float(b["rim_z_m"]) + 0.03
        return not in_basket and float(self.cfg.height_above_board(tip[None])[0]) >= 0.04

    def _go_out(self, arm: Arm, out: WayOut, speed_percent: float, label: str) -> None:
        speed, accel = pace(speed_percent)
        if float(np.abs(arm.target() - out.q).max()) > 0.05:
            raise RobotError("左臂还在动。等它停稳再点一次")
        if out.keep:
            arm.squeeze(out.width_m)
        else:
            arm.spread(out.open_m)
        if len(out.route) > 1:
            arm.move(rounded([arm.target(), *out.route[:-1]], 0.02), speed * 0.6, accel, label="往上提")
        arm.move(np.array([arm.target(), out.route[-1]]), speed, accel, label=label)

    def _surroundings(self, q: np.ndarray, width: float) -> tuple[np.ndarray, bool]:
        """(现在台面上的点云（left_base），去掉了手臂本身; 是不是拍到的)。相机用不了时，用配置里竹篮的大概位置代替。"""
        try:
            return surroundings(self.cfg, self.checker, self.snap(FULL_FRAMES).result(), q, width), True
        except Exception as exc:
            self.log(f"拍不到照片（{exc}），按竹篮平时的位置避让。")
        b, a = self.cfg.basket, np.linspace(0.0, 2 * np.pi, 60, endpoint=False)
        disc = np.concatenate([np.column_stack([np.cos(a), np.sin(a)]) * r for r in np.arange(0.01, float(b["radius_m"]) + 0.02, 0.01)]) + b["center_xy_m"]
        return np.column_stack([disc, np.full(len(disc), float(b["handle_z_m"]))]), False

    # ---------------------------------------------------------------- 抓一个
    def _pick(self, arm: Arm, nxt: Next, rest: list[int] | None, last: Got | None, run_dir: Path, final: bool) -> Got:
        """抓一个放进竹篮，停在松手的地方。rest: 之后还要抓哪些。last: 上一个是怎么放下的（手臂就停在那里）。final: 抓完就停，不用提前算下一个。"""
        plan, arm.worst_lag, self._marks = nxt.plan, 0.0, [("", arm.now())]
        del arm.trace[:]
        self.step("approach", "running")
        self._show(nxt, run_dir)
        ahead = self.mind.ask("next", [plan.drop, plan.above_basket], rest, nxt.id) if not final else None
        try:
            got = self._grasp(arm, plan, last, run_dir)
            if got.touched_m is None:
                return got
            return self._deliver(arm, nxt, got.touched_m, ahead, run_dir)
        finally:
            if arm.trace:
                self._save(np.savez_compressed, run_dir / "trace.npz", trace=np.array(arm.trace))

    def _mark(self, arm: Arm, name: str) -> None:
        self._marks.append((name, arm.now()))

    def _grasp(self, arm: Arm, plan: PlannedPickAndPlace, last: Got | None, run_dir: Path) -> Got:
        """到物体上方 → 看一眼夹爪、修正 → 伸下去 → 合爪。没夹到就退回物体上方。"""
        held = last.touched_m if last is not None and last.carried else None
        glimpse = Glimpse(self, arm, plan, rounded(plan.go, plan.go_corners))
        self._swing(arm, plan.go, plan.go_corners, plan.open_width_m, held, back_to_drop=True, watch=glimpse)
        if arm.spread(plan.open_width_m) < plan.open_width_m - 0.006 and arm.spread(plan.open_width_m, timeout_s=1.5) < plan.open_width_m - 0.006:
            if self._jammed:
                raise RobotError(f"夹爪张不开。看看它是不是卡住了（要张到 {plan.open_width_m * 1000:.0f}mm，只到 {arm.read()[1] * 1000:.0f}mm）")
            self._jammed = True
            self.step("approach", "error")
            return Got(False, "手指碰到了旁边的东西，张不开")
        self._jammed = False
        self._mark(arm, "go")
        arm.settle()
        look = last.glance if last is not None and last.glance is not None else Glance(True, True)
        aimed = self._aim(arm, plan, look.shift_m, run_dir, glimpse, look.veiled)
        self._mark(arm, "aim")
        if aimed is None:
            self.step("approach", "error")
            return Got(False, "没看见它还在原来的地方（被拿走、碰动了，或者一直被挡着）", away=True)
        plan.approach_path, plan.lift_path = aimed
        down = rounded([arm.target(), *plan.approach_path], 0.02)
        short = arm.approach(down, self._tip_speed(down, APPROACH_MPS * self.share), self.accel)
        self._mark(arm, "down")
        touched, note = None, "合到底也没夹到东西"
        if short and self._fingertip_height(arm.read()[0]) > ON_BOARD_M:
            note = "手指提前碰到了东西，没有硬抓"       # 顶着物体合爪，仿真里 9 次只成 1 次，还可能把手指卡进去
        else:
            if self._fingertip_height(plan.approach_path[-1]) < TOUCH_DOWN_M:
                arm.hold_here()        # 抓薄片时手指是贴着板面的：先卸掉压力再合，免得手指被板面拖住
            touched = self._close(arm, float(plan.candidate.width_m))
        self._mark(arm, "close")
        if touched is None:
            self.step("approach", "error")
            arm.spread(plan.open_width_m)
            here = max(1, int(np.argmin(np.abs(down - arm.target()).max(1))))      # 可能停在半路，只往回走，不再往下压
            arm.move(down[here::-1], self._tip_speed(down[here::-1], 0.10), self.accel, label="原路退出")
            return Got(False, note)
        self.log(f"碰到物体，夹爪读数 {touched * 1000:.1f}mm（预计 {plan.candidate.width_m * 1000:.0f}mm）")
        self.step("approach", "done")
        return Got(True, "", touched)

    def _carry(self, arm: Arm, plan: PlannedPickAndPlace, touched: float) -> tuple[bool, bool]:
        """抬起，搬到篮子上方。返回 (走到了没有, 东西是不是掉在了竹篮外面)。

        只看手指：东西滑出去的时候手指一下子收进去一截。软的东西只会慢慢瘪下去，在手里转了一下的会停住，所以拿不准就再合一下确认。
        """
        path, n = rounded([arm.target(), *plan.way_to_basket[1:]], plan.way_corners), round(0.12 * HZ)
        seen: list[float] = []               # 每个控制周期手指的读数
        slip, early = None, False            # 第几个读数的时候认定东西滑出去了；是不是刚抬起来就掉了

        def closing(i: int) -> bool:
            """到第 i 个读数为止的 0.12 秒里，手指收得很快。"""
            return i >= n and seen[i - n] - seen[i] > SLIP_MPS * n / HZ

        def watch(t: float, w: float, left: float) -> bool:
            nonlocal slip, early
            seen.append(w)
            if slip is None and (w < min(EMPTY_M, touched - 0.003) or (touched - w > SLIP_M and closing(len(seen) - 1))):
                slip, early = len(seen) - 1, t < TURN_BACK * (t + left)
            return early

        gone = lambda: not arm.still_holding() or arm.read()[1] < min(EMPTY_M, touched - 0.003)        # noqa: E731
        while True:
            begin = len(arm.trace)
            arm.move(path, self.speed, self.accel, during=watch, label="搬向竹篮", weight=LOADED)
            if not early:
                break
            if gone():
                return False, True
            path = path[int(np.argmin(np.abs(path - arm.target()).max(1))) :]           # 只是在手里转了一下，变窄了：接着搬
            touched, slip, early = arm.read()[1], None, False
            seen.clear()
        if (slip is None and touched - arm.read()[1] < DOUBT_M) or not gone():
            return True, False
        # 往回找到手指开始收的那一刻：东西就从那时手在的地方，照手当时的速度飞出去，看落到篮沿那么高的时候在不在篮口里
        i = len(seen) - 1 if slip is None else slip
        while closing(i):
            i -= 1
        tips = np.array([self._tip(row[6:12].astype(np.float64)) for row in arm.trace[begin + max(0, i - 3) : begin + i + 1]])
        centre, radius, rim = plan.basket
        v, fall = (tips[-1] - tips[0]) * HZ / max(1, len(tips) - 1), max(0.0, tips[-1, 2] - rim)
        return True, float(np.linalg.norm((tips[-1] + v * np.sqrt(2.0 * fall / 9.81))[:2] - centre)) > radius - INSIDE_M

    def _deliver(self, arm: Arm, nxt: Next, touched: float, ahead: Later | None, run_dir: Path) -> Got:
        """抬起 → 搬到篮子 → 松手，松手的同时拍一张，看能不能接着抓下一个。"""
        plan = nxt.plan
        self.step("lift", "running")
        there, lost = self._carry(arm, plan, touched)
        self._mark(arm, "carry")
        if not there:
            self.step("lift", "error")
            return Got(False, "抬起时滑掉了", touched)
        self.step("lift", "error" if lost else "done")
        self.step("drop", "running")
        w, wide = arm.read()[1], float(plan.candidate.width_m)
        held = min(touched, w)
        got = Got(not lost, "搬运途中掉了" if lost else "已在竹篮里松手", held, at_basket=True, sure=held >= EMPTY_M)
        release = min(float(self.cfg.safety["gripper_open_m"]), max(w + RELEASE_M, wide + LOOSE_M))
        if not lost:
            arm.fingers(release)
        arm.settle(STEADY_RAD, 0.4)              # 指令走完了，手臂还要一会儿才真正停下；手指正好趁这时候张开
        photo = self.snap(QUICK_FRAMES)
        q, opening = arm.read()
        if not lost:
            arm.spread(release, enough_m=max(w + FREE_M, wide))
        if not lost and held >= SOFT_M:
            try:
                views = self._wait(photo, arm)
                self._save(save_snapshot, {"cam_high": views["cam_high"]}, run_dir / "drop", small=True)
                look = self.mind.ask("glance", views["cam_high"], q, opening, nxt.id, None, got.sure)
                got.glance = self._wait(look, arm)
                got.sure = got.sure or got.glance.gone
            except OperatorStopped:
                raise
            except Exception as exc:                       # 相机没出图：转开手臂重新认一遍就是
                self.log(f"松手时的照片没拍成（{exc}）。")
        self._mark(arm, "drop")
        self.step("drop", "done")
        if ahead is not None and got.glance is not None and got.glance.ok:
            try:
                got.following = self._wait(ahead, arm)
            except OperatorStopped:
                raise
            except Exception as exc:
                self.log(f"下一个没算出来（{exc}），重新认一遍。")
            self._mark(arm, "wait")
        return got

    def _aim(self, arm: Arm, plan: PlannedPickAndPlace, shift: np.ndarray, run_dir: Path, glimpse: Glimpse | None = None, veiled: bool = False) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
        """停在物体上方时看一眼。夹爪的实际位置和计算的差多少，伸下去和抬起时就补多少，看不清就按原计划走。物体已经不在原处，就返回 None。

        shift: 认出来以后物体又被碰得挪了多少（left_base），一起补上。glimpse: 路上看的那一眼。veiled: 它可能被碰动了，得看见它没动才伸下去。
        """
        q, w = arm.read()
        usual, seen, since, still, self._rise = self._usual_off(q), None, None, 0, None
        path = [*plan.approach_path, *plan.lift_path]
        want = np.array([self.kin.fk_link6(p) for p in path])
        try:
            while True:
                views = self._wait(self.snap(QUICK_FRAMES), arm)
                self._save(save_snapshot, views, run_dir / "aim", small=True)
                there = self._eyes.submit(self._seen_standing, views["cam_high"], q, w, plan)
                seen = self.gripper_view.look(views, q, w, usual)
                where, moved = there.result()
                still = still + 1 if where == "hand, still" else 0
                if not where.startswith("hand") or still >= HAND_STILL:
                    break
                if since is None:
                    since = arm.now()
                    self.log("有东西伸到木板上方了，停在这里不往下伸，拿开以后继续。")
                elif arm.now() - since > HAND_WAIT_S:
                    raise RobotError("木板上方一直有东西。拿开以后再点一次")
                arm.rest(0.2)
            if still or where == "hidden" and since is not None:     # 木板上变样了，或者手来过、现在又看不见它：不赌，重新认
                where = "gone"
            elif where == "hidden" and glimpse is not None:
                where, moved = glimpse.result()
                where = "gone" if where == "hidden" and veiled else where
            if where == "gone" and self._doubts < DOUBTS:
                self._doubts += 1
                return None
            if where == "moved":
                shift = moved
                self.log(f"它被碰得挪了 {np.linalg.norm(moved) * 1000:.0f}mm，跟着挪过去抓。")
        except (OperatorStopped, RobotError):
            raise
        except Exception as exc:        # 相机没出图不耽误抓，手臂不能因此停在半路
            self.log(f"看夹爪的照片没拍成（{exc}）。")
        self._doubts = 0
        want[:, :3, 3] += shift
        if seen is None or not seen.clear:
            self.log("没看清夹爪，按标定的位置伸下去。")
        else:
            off = float(np.linalg.norm(seen.extra))
            text = f"照片里夹爪比{'平时多' if usual.any() else '计算的'}偏 {off * 1000:.1f}mm、{abs(np.degrees(seen.yaw)):.1f}°"
            if seen.small:
                want = seen.undo(want)
                self.log(f"{text}，伸下去时补上。" + ("⚠️ 偏得比平时多，建议重新标定。" if off > USUAL_M else ""))
            else:
                self.log(f"⚠️ {text}，太多了，没有照它补。可能认错了边缘；连着几次都这样，就是相机被碰过或者螺丝松了，请检查。")
                seen = None
        if seen is None or not seen.clear:
            want[:, :3, 3] -= usual
            if not shift.any() and not usual.any():
                return plan.approach_path, plan.lift_path
        moved = [self.kin.nudge(p, T) for p, T in zip(path, want)]
        n = len(plan.approach_path)
        return moved[:n], moved[n:]

    def _before_covered(self, plan: PlannedPickAndPlace, path: np.ndarray) -> float:
        """手臂沿 path 伸过去，路上什么时候拍（出发后几秒）：最后一次挡住物体之前。到了也不挡、一路都挡着，都不用拍，返回无穷大。"""
        before = self._stage.before if self._stage is not None else None
        if before is None:
            return float("inf")
        way = timed(path, self.speed, self.accel)
        times = np.linspace(0.0, way.seconds, 12)
        for k in range(len(times) - 1, -1, -1):
            if self._arm_in(before.view, 0.08, way.at(times[k]), blur=True)[plan.obj.mask_high].mean() <= COVERED:
                return float("inf") if k == len(times) - 1 else max(0.0, times[k] - AHEAD_S)
        return float("inf")

    def _arm_in(self, view: CameraView, opening_m: float, *qs: np.ndarray, blur: bool = False) -> np.ndarray:
        """手臂在这几个姿势时一共挡住哪些像素。blur: 它在动，位置只能估个大概，周围多留一圈。"""
        arm = np.logical_or.reduce([arm_pixels(view, apply(self.cfg.T_board_left, self.checker.all_arm_cloud(q, opening_m))) for q in qs])
        return cv2.dilate(arm.astype(np.uint8), np.ones((BLUR_PX, BLUR_PX), np.uint8)) > 0 if blur else arm

    def _seen_moving(self, photo: Later, q0: np.ndarray, q1: np.ndarray, opening_m: float, plan: PlannedPickAndPlace) -> tuple[str, np.ndarray]:
        """路上拍的那张：拍的时候手臂在 q0 和 q1 中间的某个地方，三处都当它挡着。"""
        return self._where(photo.result()["cam_high"], self._arm_in(self._stage.before.view, opening_m, q0, (q0 + q1) / 2, q1, blur=True), plan)

    def _seen_standing(self, view: CameraView, q: np.ndarray, opening_m: float, plan: PlannedPickAndPlace) -> tuple[str, np.ndarray]:
        """停在上方拍的那张。人手伸在木板上方时返回 hand，和上一眼比一动不动的是 hand, still。"""
        before = self._stage.before if self._stage is not None else None
        if before is None:
            return "here", np.zeros(3)
        return self._where(view, self._arm_in(before.view, opening_m, q), plan, hands=True)

    def _where(self, view: CameraView, arm: np.ndarray, plan: PlannedPickAndPlace, hands: bool = False) -> tuple[str, np.ndarray]:
        """要抓的还在不在认出它的地方：here | hidden 看不见 | gone 不在了 | moved 挪了一点，后面是挪了多少（left_base）。arm: 手臂挡住的像素。hands: 顺便看人手在不在。"""
        before, mask, up = self._stage.before, plan.obj.mask_high, plan.obj.height_m
        now = before.after(dataclasses.replace(view, T_left_cam=self.cfg.T_board_left @ view.T_left_cam), arm)
        if hands:
            board, last = polygon_mask(view.depth_m.shape, roi_polygon(before.view, self.cfg, 0.0), roi_polygon(before.view, self.cfg, 0.10)), self._rise
            self._rise = now.rise
            if now.reached_into(board, WIDE_PX):
                return "hand, still" if unmoving(now.rise, last, board & ~now.hidden) else "hand", np.zeros(3)
        where, px = now.where(mask, self._stage.taken_up & ~mask, up)
        return where, self.cfg.T_left_board[:3, :3] @ slid(before.view, mask, up, px) if where == "moved" else np.zeros(3)

    def _usual_off(self, q: np.ndarray) -> np.ndarray:
        """手平时就比算出来的偏多少（left_base）。量过的只有高低（lift_m），但照片里左右看不出偏，所以是沿着相机的视线偏的。"""
        sight = toward_cameras([self.cfg.T_left_from_cam(n)[:3, 3] for n in TOP_CAMERAS], self._tip(q))
        return sight * self.lift_m / float(sight @ self.cfg.T_left_board[:3, 2])

    def _tip_speed(self, path: np.ndarray, mps: float) -> np.ndarray:
        """沿 path 走时指尖不超过 mps，路径上每个点的关节限速。"""
        T = self.kin.fk_batch(path)["link6"]
        tip = T[:, :3, 3] + TIP_Z_M * T[:, :3, 2]
        far = np.linalg.norm(np.diff(tip, axis=0), axis=1)
        turn = np.abs(np.diff(path, axis=0)).max(1)
        v = np.minimum(self.speed, max(mps, 0.04) * turn / np.maximum(far, 1e-6))
        return np.maximum(np.r_[v, v[-1:]], 0.03)

    def _tip(self, q: np.ndarray) -> np.ndarray:
        """两个指尖中间的位置（left_base）。"""
        T = self.kin.fk_link6(q)
        return T[:3, 3] + TIP_Z_M * T[:3, 2]

    def _fingertip_height(self, q: np.ndarray) -> float:
        """指尖最低的地方离板面多高。"""
        T = self.kin.fk_link6(q)
        tips = np.array([[x, 0.0, TIP_Z_M] for x in FINGER_X_M])
        return float(self.cfg.height_above_board(tips @ T[:3, :3].T + T[:3, 3]).min()) + self.lift_m

    # ---------------------------------------------------------------- 一个接一个
    def run(self, *, picks: list[int] | None = None, prompt: str = "", use_sam: bool = True, speed_percent: int = 50, max_attempts: int = 60,
            only_one: bool = False, known: Stage | None = None) -> Result:
        """抓到木板清空，或者抓完 picks 里的那几个（按这个顺序，别的不碰）。only_one: 抓走一个就停。

        known: 网页上正看着的那次识别。木板没变过的话直接用它，不重新认。抓完手臂停在拍照位，不挡相机，下次马上能开始。
        """
        if self.open_arm is None:
            raise RobotError("没有连接手臂")
        self.speed, self.accel = pace(speed_percent)
        self.share = speed_percent / 100.0
        q, _ = self.read_pose()              # 读不到关节角就别往下走了
        self._check_light()
        rig, out = self.cfg.left_arm, None
        if not self._near(q, rig.look) and not self._near(q, rig.park):          # 断电趴着，或者上次停在了半路
            self.step("park", "running")
            out = self._way_out(rig.look)
            if out.keep:
                raise RobotError(MAY_HOLD)
        with self.open_arm(speed_percent) as arm:
            if out is not None:
                self.log("左臂先起身，转到旁边的拍照位。")
                self._go_out(arm, out, min(speed_percent, 30), "转到拍照位")
            res = self._run(arm, list(picks) if picks is not None else None, prompt, use_sam, max_attempts, only_one, known)
        each = f"，平均 {res.seconds:.1f} 秒一个" if res.placed > 1 else ""
        self.log(f"结束：{res.message}。抓了 {res.attempts} 次，放进竹篮 {res.placed} 个{each}。" + "".join(f"\n  没抓：{w}" for w in res.left))
        return res

    def _check_light(self) -> None:
        """黑着灯什么都认不出来，手臂先别动。"""
        check_light(self._wait(self.snap(QUICK_FRAMES))["cam_high"])

    @staticmethod
    def _close(arm: Arm, width_m: float) -> float | None:
        """合上手指，返回碰到物体时的读数；没碰到是 None。"""
        return arm.close_on_object(width_m)

    def _unchanged(self, arm: Arm, known: Stage | None) -> bool:
        """木板和网页上看着的那次识别比，有没有变过。那次手臂要是挡着木板，底下有什么不知道，也得重新认。"""
        if known is None:
            return False
        if known.hidden > SHADED:
            self.log("刚才手臂挡着一块木板，现在让开了，重新认一遍。")
            return False
        q, w = arm.read()
        look: Glance = self._wait(self.mind.ask("glance", self._wait(self.snap(QUICK_FRAMES), arm)["cam_high"], q, w), arm)
        if not look.ok:
            self.log(f"木板上和刚才看的不一样了（{look.why}），重新认一遍。")
        return look.ok

    def _run(self, arm: Arm, wanted: list[int] | None, prompt: str, use_sam: bool, max_attempts: int, only_one: bool, known: Stage | None) -> Result:
        res, self._jammed = Result(), False            # _jammed: 上一次手指没张开。偶尔是碰到了旁边的东西，连着两次就是夹爪坏了
        self.mind.ask("again")
        self._to_look(arm)
        stage = self._stage = known if self._unchanged(arm, known) else self.see(arm, prompt=prompt, use_sam=use_sam)
        begin, self._doubts = arm.now(), 0
        wanted = stage.renumber(wanted) if wanted is not None else None
        if wanted is not None and (missing := [i for i in wanted if i not in {o["id"] for o in stage.objects}]):
            self.log(f"选的东西里有 {len(missing)} 个已经不在木板上了。")
            wanted = [i for i in wanted if i not in missing]
        self.publish(picks=wanted, goal=len(wanted) if wanted is not None else sum(o["state"] == "free" for o in stage.objects), placed=0, lost=0)
        free = {o["id"] for o in stage.objects if o["state"] == "free"}
        here = set(wanted) if wanted is not None else free       # 这一轮要抓的：没抓走就不见了，得说出来
        aside = free - here                  # 没选的：不算在这一轮里，可是不见了也得说
        others: list[int] = []               # 挨在一起、这次一起抓的另外几个
        along: set[int] = set()              # 其中抓成了的
        told: set[int] = set()               # 已经说过不见了的

        def placed(number: int, all_of_it: bool = True) -> None:
            res.placed += 1
            res.seconds = (arm.now() - begin) / res.placed
            along.update(others)
            if all_of_it:
                here.discard(number)
            if wanted is not None and all_of_it:
                wanted.remove(number)
            self.publish(picks=wanted, placed=res.placed, seconds=res.seconds, done=number if all_of_it else None)
            self.log(f"第 {res.attempts} 次抓取成功：照片确认物体已经离开木板。")

        def account(stage: Stage, tried: tuple[int, bool | None] | None, last: Got | None, plan: PlannedPickAndPlace | None) -> None:
            """重新认过以后对账：放进竹篮几个，不见了几个，还要抓哪些。"""
            nonlocal wanted, here, told, aside
            here, aside = (set(stage.renumber(list(ids))) for ids in (here, aside))
            wanted = stage.renumber(wanted) if wanted is not None else None
            if stage.back:                         # 手臂挡着没看到、只凭手指的读数算抓走了的，其实还在
                res.placed -= len(stage.back)
                here.update(stage.back)
                self.log(f"⚠️ 以为抓走了的 {len(stage.back)} 个其实还在木板上。")
                if wanted is not None:
                    wanted[:0] = stage.back
                self.publish(picks=wanted, placed=res.placed)
            if tried is not None:
                self._settle_account(res, stage, tried[0], last, plan, placed)
            if with_it := along & here & set(stage.missing):
                here -= with_it
                wanted = [i for i in wanted if i not in with_it] if wanted is not None else None
                res.placed += len(with_it)
                self.log(f"挨着它的 {len(with_it)} 个也一起放进竹篮了。")
            lost = here & set(stage.missing)
            if new := lost - told - {tried[0] if tried is not None else None}:
                self.log(f"⚠️ 有 {len(new)} 个没抓就不见了：可能和别的一起抓走了，也可能碰掉在旁边了，请看一下。")
            if off := aside & set(stage.missing):
                aside -= off
                self.log(f"⚠️ 没选的 {len(off)} 个也不见了：可能本来就和它连着、一起抓走了，也可能碰掉在旁边了，请看一下。")
            told, res.lost = told | lost, len(lost)
            self.publish(picks=wanted, placed=res.placed, lost=res.lost)
            if wanted is not None:                 # 选的那个其实是挨在一起的两个，剩下的也要抓
                split = [o["id"] for o in stage.objects if o["part_of"] in wanted and o["state"] == "free"]
                wanted += split
                here.update(split)

        last: Got | None = None
        plan: PlannedPickAndPlace | None = None
        stay, again_at = False, 0            # 手还停在竹篮上方没转开；上次给跳过的物体重新机会时，已经放进去几个
        while True:                          # 每认一遍木板，就从这里重新开始
            self.step("grasp", "running")
            nxt: Next = self._wait(self.mind.ask("next", [plan.drop, plan.above_basket] if stay else [arm.target()], wanted), arm)
            self.step("grasp", "done" if nxt.plan is not None or not nxt.why else "error")
            self.step("plan", "done" if nxt.plan is not None else "idle")
            if nxt.plan is None and stay:          # 手臂挡着一块，那里可能还有：转开看一遍全的
                self._to_look(arm, plan, last)
                stage, stay, last = self.see(arm, prompt=prompt, use_sam=use_sam), False, None
                res.looks += 1
                account(stage, None, None, None)
                continue
            if nxt.plan is None and nxt.notes and res.placed > again_at and not self.enough() and res.attempts < max_attempts:
                self.log(f"前面跳过的 {len(nxt.notes)} 个，旁边空出来了，再试一轮。")
                again_at = res.placed
                self.mind.ask("again")
                continue
            if self.enough():
                if stay:
                    self._to_look(arm, plan, last)
                res.message = "按你说的停下了"
                return res
            if nxt.plan is None:
                self.publish(why=nxt.why, notes=nxt.notes)
                left = [o for o in stage.objects if o["state"] != "done" and (wanted is None or o["id"] in wanted)]
                res.left = [f"{o['name']}：{nxt.why.get(o['id']) or o['why'] or nxt.notes.get(o['id']) or '没有走得通的路线'}" for o in left]
                res.message = "剩下的抓不了" if left else "木板上没有能抓的物体了" if wanted is None else f"能抓的都抓完了，选的里有 {len(wanted)} 个找不到了" if wanted else "选的都抓完了"
                return res
            last, tried = last if stay else None, None
            while nxt is not None and nxt.plan is not None and res.attempts < max_attempts:         # 流水线：一个接一个，不回来
                self._check_stop()
                res.attempts += 1
                plan, number, others, run_dir = nxt.plan, nxt.id, nxt.others, self.new_run_dir()
                self.publish(now=number)
                self.log(f"第 {res.attempts} 次，抓{nxt.text}")
                rest = [i for i in wanted if i != number] if wanted is not None else None
                last = self._pick(arm, nxt, rest, last, run_dir, only_one or self.enough() or res.attempts >= max_attempts)
                self._note(run_dir, nxt, last, arm)
                look, nxt = last.glance, last.following
                if last.away:                  # 没有真的抓，不算一次
                    tried, res.attempts = None, res.attempts - 1
                    self.log(f"{last.note}，没有往下伸，重新认一遍。")
                elif look is None or not look.gone:
                    tried = (number, last.carried if last.sure or not last.carried else None)          # 说不准抓没抓到，重新认一遍再说
                else:
                    placed(number)
                if last.carried and not last.sure:
                    self.log(f"手指几乎合到底了，分不出夹没夹住{f'（{look.why}）' if look is not None and look.why else ''}，重新认一遍。")
                if look is not None and look.hand:
                    self._wait_for_hand(arm)
                elif look is not None and not look.ok and last.sure:
                    self.log(f"松手时看了一眼：{look.why}，重新认一遍。")
                if self.enough():
                    break
            stay = last.at_basket and plan.hides < ASIDE and not self.enough() and not only_one and res.attempts < max_attempts
            if stay:                               # 手就停在竹篮上方，不转开，原地重新认
                try:
                    stage = self.see(arm, prompt=prompt, use_sam=use_sam, tried=tried, at_basket=True)
                except SensingError as exc:
                    self.log(f"在这里看不清（{exc}），转开再看。")
                    stay = False
            if not stay:
                self._to_look(arm, plan, last)
                stage = self.see(arm, prompt=prompt, use_sam=use_sam, tried=tried)
            res.looks += 1
            account(stage, tried, last, plan)
            if only_one and (res.placed or number in stage.missing):
                res.message = "已放进竹篮" if res.placed else "物体不在木板上，也没确认放进竹篮"
                return res
            if self.enough() or res.attempts >= max_attempts:
                if stay:
                    self._to_look(arm, plan, last)
                res.message = "按你说的，抓完手上这个就停了" if self.enough() else f"已经抓了 {max_attempts} 次，先停下"
                return res

    def _settle_account(self, res: Result, stage: Stage, number: int, got: Got, plan: PlannedPickAndPlace, placed: Callable[..., None]) -> None:
        """重新认过以后，看刚才那次到底抓没抓到。"""
        if stage.fate == "left":
            times = self._wait(self.mind.ask("missed", number, plan))
            note = got.note if not got.carried else "手里以为夹住了，但照片里它还在木板上"
            self.log(f"第 {res.attempts} 次没抓成：{note}。" + ("换一种抓法再试。" if times < TRIES_PER_OBJECT else "这个物体先跳过。"))
        elif stage.fate == "new":
            self.log(f"第 {res.attempts} 次没抓成：{got.note}。木板上多出了几个认不准的东西，其中一个多半就是它。")
        elif got.carried:
            placed(number, stage.fate == "gone")
        else:
            self.log(f"⚠️ {got.note}，照片里木板上也找不到它，可能掉到旁边了，请看一下。")

    def _wait_for_hand(self, arm: Arm) -> None:
        """有人把手伸进来了：在篮子上方等到手拿开。"""
        self.log("有东西伸到木板上方了，先不动，拿开以后继续。")
        for _ in range(60):
            arm.rest(0.5)
            q, w = arm.read()
            look: Glance = self._wait(self.mind.ask("glance", self._wait(self.snap(QUICK_FRAMES), arm)["cam_high"], q, w), arm)
            if not look.hand:
                return
        raise RobotError("木板上方一直有东西。拿开以后再点一次")

    def _note(self, run_dir: Path, nxt: Next, got: Got, arm: Arm) -> None:
        """这一次的经过，存下来以后查问题用。"""
        look = got.glance
        row = {
            "object": nxt.name, "carried": got.carried, "note": got.note, "touched_mm": None if got.touched_m is None else round(got.touched_m * 1000, 1),
            "planned_width_mm": round(float(nxt.plan.candidate.width_m) * 1000, 1), "worst_lag_deg": round(float(np.degrees(arm.worst_lag)), 1), "speed": self.share,
            "seconds": {name: round(t - before, 2) for (_, before), (name, t) in zip(self._marks[:-1], self._marks[1:])},
            "glance": None if look is None else {"ok": look.ok, "gone": look.gone, "why": look.why, "shift_mm": [round(float(v) * 1000, 1) for v in look.shift_m]},
        }
        self._save(lambda: (run_dir / "attempt.json").write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"))


__all__ = ["Arm", "Got", "PickPipeline", "Result", "RobotError"]

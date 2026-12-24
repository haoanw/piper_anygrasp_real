"""抓取主流程，网页控制台、命令行和离线仿真共用。

拍照找物体 → 选抓法并规划 → 执行 → 再拍照核对。没抓到就避开失败的抓法重来，直到物体离开木板。
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any, Callable, ContextManager, Protocol

import numpy as np
from scipy.spatial import cKDTree

from .cameras import CameraView, save_snapshot
from .collision import CollisionChecker
from .config import BenchConfig
from .grasp import propose_grasps
from .gripper_view import GripperView
from .kinematics import TIP_Z_M, PiperKinematics
from .perception import DetectedObject, ScenePerception, perceive_scene, retarget, surroundings
from .planner import FailedGrasp, PickToBasketPlanner, PlannedPickAndPlace, explain_failure
from .robot_left import OperatorStopped, RobotError
from .segment import SensingError
from .visualize import render_overview

TRIES_PER_OBJECT = 3
SURE = 0.90                     # 预计成功率到这么高就不再比较别的物体，直接抓
AT_POSE_RAD = 0.08              # 离停靠位/拍照位这么近就算在那里
FINGER_X_M = (-0.011, 0.011)    # 指尖的两条棱（link6 的 X 方向）
TOUCH_DOWN_M = 0.001            # 计划里指尖离板面不到这么高，就是要贴着板面抓
ON_BOARD_M = 0.012              # 手指被顶住时指尖离板面不到这么高，顶着的就是木板
EMPTY_M = 0.008                 # 合到底时的读数小于这么多，手里就是空的（空手合到底读数是 1.5~4.5 mm）


class Arm(Protocol):
    """执行时用到的手臂接口：真机是 SafeLeftArm，仿真是 tools/simkit.py 的 SimArm。"""

    def read(self) -> tuple[np.ndarray, float]: ...
    def move_to(self, q_target: np.ndarray, *, max_joint_speed_rad_s: float, label: str = "") -> Any: ...
    def move_path(self, waypoints: list[np.ndarray], *, max_joint_speed_rad_s: float, label: str = "") -> Any: ...
    def approach(self, waypoints: list[np.ndarray], *, max_joint_speed_rad_s: float) -> float: ...
    def hold_here(self) -> None: ...
    def set_gripper(self, width_m: float, *, wait_s: float = 0.8) -> float: ...
    def close_on_object(self, width_m: float) -> float | None: ...
    def squeeze(self, touched_m: float) -> None: ...
    def still_holding(self) -> bool: ...


@dataclasses.dataclass
class Look:
    """一次拍照和识别的结果。"""

    views: dict[str, CameraView]
    scene: ScenePerception
    q: np.ndarray
    opening_m: float
    run_dir: Path


@dataclasses.dataclass
class Attempt:
    """一次抓取的经过。carried = 手指的读数显示物体一直夹到了松手为止。"""

    carried: bool
    note: str
    touched_m: float | None = None


@dataclasses.dataclass(eq=False)
class Tried:
    """抓过但还在木板上的物体。"""

    obj: DetectedObject
    failed: list[FailedGrasp] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Result:
    placed: int = 0                 # 放进竹篮的
    attempts: int = 0               # 一共抓了几次
    lost: int = 0                   # 离开了木板，但不确定在不在竹篮里
    left: list[str] = dataclasses.field(default_factory=list)   # 还在木板上的物体，以及为什么没抓
    message: str = ""


def _sizes(o: DetectedObject) -> np.ndarray:
    return np.sort(o.high - np.array([o.low[0], o.low[1], 0.0]))


def _same_size(a: DetectedObject, b: DetectedObject) -> bool:
    """三个方向的尺寸从小到大对得上（倒下、转了方向也算同一个）。"""
    x, y = _sizes(a), _sizes(b)
    return bool(np.all(np.abs(x - y) <= 0.012 + 0.30 * np.maximum(x, y)))


def _apart(a: DetectedObject, b: DetectedObject) -> float:
    return float(np.linalg.norm(((a.low + a.high) / 2.0 - (b.low + b.high) / 2.0)[:2]))


def find_again(target: DetectedObject, before: ScenePerception, after: ScenePerception, carried: bool) -> DetectedObject | None:
    """抓过之后，target 还在不在木板上：先把没动过的其他物体对上号，剩下的里面找大小一样的。

    两个挨着的物体可能一次被看成一个、下一次又分开，大小就对不上了。这时手里没夹住东西的话，原地附近多出来的就算是它。
    """
    left = [*after.objects, *after.skipped]
    for o in (o for o in (*before.objects, *before.skipped) if o is not target):
        same = [a for a in left if _apart(o, a) < 0.025 and _same_size(o, a)]
        if same:
            left = [a for a in left if a is not min(same, key=lambda a: _apart(o, a))]
    reach = float(np.linalg.norm((target.high - target.low)[:2])) / 2.0 + 0.04
    area = lambda o: float(np.prod((o.high - o.low)[:2]))        # noqa: E731
    same = [a for a in left if _same_size(target, a)] or [a for a in left if not carried and _apart(target, a) < reach and area(a) > 0.2 * area(target)]
    return min(same, key=lambda a: _apart(target, a)) if same else None


def _joined(objects: list[DetectedObject], gap_m: float = 0.015) -> list[DetectedObject]:
    """把挨得很近的物体并成整体：可能本来就是一个东西被看成了几块，也可能是靠得太紧、单独伸不进手指。"""
    groups: list[list[DetectedObject]] = []
    for o in objects:
        tree = cKDTree(o.points)
        near = [g for g in groups if any(tree.query(p.points, distance_upper_bound=gap_m)[0].min() < gap_m for p in g)]
        groups = [g for g in groups if not any(g is n for n in near)] + [[o, *(p for g in near for p in g)]]
    out = []
    for g in (g for g in groups if len(g) > 1):
        surf, hid = [p.surface if p.surface is not None else p.points for p in g], [p.hidden for p in g if p.hidden is not None]
        x1, y1, x2, y2 = np.array([p.bbox_high for p in g]).T
        out.append(dataclasses.replace(
            g[0], label="+".join(p.label for p in g), points=np.vstack([p.points for p in g]), surface=np.vstack(surf), hidden=np.vstack(hid) if hid else None,
            mask_high=np.logical_or.reduce([p.mask_high for p in g]), bbox_high=(int(x1.min()), int(y1.min()), int(x2.max()), int(y2.max())),
        ))
    return out


class PickPipeline:
    def __init__(
        self,
        cfg: BenchConfig,
        *,
        capture: Callable[[], dict[str, CameraView]],
        read_pose: Callable[[], tuple[np.ndarray, float]],
        open_arm: Callable[[int], ContextManager[Arm]] | None = None,
        new_run_dir: Callable[[], Path],
        log: Callable[[str], None] = print,
        step: Callable[[str, str], None] = lambda key, status: None,
        publish: Callable[..., None] = lambda **info: None,
        stopped: Callable[[], bool] = lambda: False,
        save_photos: bool = True,
    ) -> None:
        self.cfg = cfg
        self.kin = PiperKinematics(cfg.left_arm)
        self.checker = CollisionChecker(cfg, self.kin)
        self.planner = PickToBasketPlanner(cfg, self.kin, self.checker)
        self.capture, self.read_pose, self.open_arm, self.new_run_dir = capture, read_pose, open_arm, new_run_dir
        self.log, self.step, self.publish, self.stopped = log, step, publish, stopped
        self.save_photos = save_photos
        self.gripper_view = GripperView(cfg, self.kin, self.checker.camera_body)
        self._last_views: dict[str, CameraView] | None = None        # 手臂让开时拍的最近一张，看夹爪时用来分辨哪些是新出现的

    def _check_stop(self) -> None:
        if self.stopped():
            raise OperatorStopped("任务已停止")

    # ---------------------------------------------------------------- 拍照位、停靠位
    def _near(self, q: np.ndarray, pose: np.ndarray) -> bool:
        return float(np.abs(q - pose).max()) < AT_POSE_RAD

    def _go(self, target: np.ndarray, label: str, speed_percent: int) -> None:
        """在停靠位和拍照位之间来回：手臂收拢着，只转关节 1。"""
        rig, q = self.cfg.left_arm, self.read_pose()[0]
        if self._near(q, target):
            return
        if not (self._near(q, rig.park) or self._near(q, rig.look)):
            raise RobotError("左臂不在停靠位，请先点「回停靠位」")
        ok, why, _ = self.checker.check_segment(q, target, float(self.cfg.safety["gripper_open_m"]))
        if not ok:
            raise RobotError(f"从当前位置到{label}的路上不安全（{why}）")
        self.log(f"左臂转到{label}。")
        with self.open_arm(speed_percent) as arm:
            arm.move_to(target, max_joint_speed_rad_s=float(np.clip(speed_percent / 50.0 * 0.55, 0.18, 0.65)), label=label)

    def park(self, speed_percent: int = 25) -> None:
        """从任何地方回停靠位，急停之后也用它：先直着提起来，再转回去。

        手停在板面附近或篮子里就先松手；停在半空、手指没全张开时可能还夹着东西，那就夹紧带回停靠位，等人接住再松。
        """
        rig, open_all = self.cfg.left_arm, float(self.cfg.safety["gripper_open_m"])
        speed = float(np.clip(speed_percent / 50.0 * 0.45, 0.15, 0.45))
        q, width = self.read_pose()
        T = self.kin.fk_link6(q)
        tip = T[:3, :3] @ [0.0, 0.0, TIP_Z_M] + T[:3, 3]
        b = self.cfg.basket
        in_basket = float(np.linalg.norm(tip[:2] - b["center_xy_m"])) < float(b["radius_m"]) and tip[2] < float(b["rim_z_m"]) + 0.03
        at_home = self._near(q, rig.park)
        keep = not (at_home or in_basket or self.cfg.height_above_board(tip[None])[0] < 0.04) and width < open_all - 0.008
        opening = width if keep else min(open_all, width + 0.030)
        if at_home or self._near(q, rig.look):
            route = [rig.park]
        else:
            route = self.planner.way_home(q, opening, rig.park, self._surroundings(q, width, tip))
            if route is None:
                raise RobotError("没找到安全回停靠位的路线。请扶住左臂，用示教模式把它挪到木板上方空旷的地方，再点一次「回停靠位」")
        with self.open_arm(speed_percent) as arm:
            if float(np.abs(arm.read()[0] - q).max()) > 0.05:
                raise RobotError("左臂还在动，等它停稳再点一次")
            if keep:
                arm.squeeze(width)
            else:
                arm.set_gripper(opening, wait_s=0.6)
            arm.move_path(route[:-1], max_joint_speed_rad_s=speed * 0.6, label="往上提")
            arm.move_to(route[-1], max_joint_speed_rad_s=speed, label="回停靠位")
            if keep:
                self.log("⚠️ 手里可能还夹着东西，所以没有松手。请用手接住，再点一次「回停靠位」就会张开。")
            else:
                arm.set_gripper(open_all, wait_s=0.6)

    def _surroundings(self, q: np.ndarray, width: float, tip: np.ndarray) -> np.ndarray:
        """现在台面上的点云（left_base），去掉手臂本身，也去掉手边 10 cm 内的东西。相机用不了时用配置里竹篮的大概位置代替。"""
        try:
            pts = surroundings(self.cfg, self.checker, self.capture(), q, width)
        except Exception as exc:
            self.log(f"拍不到照片（{exc}），按竹篮平时的位置避让。")
            b, a = self.cfg.basket, np.linspace(0.0, 2 * np.pi, 60, endpoint=False)
            disc = np.concatenate([np.column_stack([np.cos(a), np.sin(a)]) * r for r in np.arange(0.01, float(b["radius_m"]) + 0.02, 0.01)]) + b["center_xy_m"]
            pts = np.column_stack([disc, np.full(len(disc), float(b["handle_z_m"]))])
        return pts[np.linalg.norm(pts - tip, axis=1) > 0.10]

    # ---------------------------------------------------------------- 拍照、识别
    def look(self, prompt: str = "", use_sam: bool = True) -> Look:
        """拍照并找出木板上的物体。画面不可靠时重拍一次，再不行就抛 SensingError。"""
        for last in (False, True):
            self._check_stop()
            self.step("capture", "running")
            run_dir = self.new_run_dir()
            q, opening = self.read_pose()
            views = self.capture()
            if self.save_photos:
                save_snapshot(views, run_dir / "snapshot")
            self.step("capture", "done")
            self._check_stop()
            self.step("perceive", "running")
            t0 = time.monotonic()
            try:
                scene = perceive_scene(self.cfg, views, self.checker, q, opening, prompt=prompt, use_sam=use_sam)
                break
            except SensingError as exc:
                self.step("perceive", "error")
                if last:
                    raise
                self.log(f"这张照片不可靠，重拍一次：{exc}")
                time.sleep(0.5)
        self._last_views = views
        seen = "、".join(f"{o.label} {self._size_text(o)}" for o in scene.objects) or "没有可抓的物体"
        self.log(f"识别完成（{time.monotonic() - t0:.1f}s），木板上：{seen}。")
        for o in scene.skipped:
            self.log(f"看得到但抓不了：{o.label} {self._size_text(o)}，{o.reason}")
        self.publish(scene_info=self._scene_info(scene), run_id=run_dir.name)
        self.step("perceive", "done")
        return Look(views, scene, q, opening, run_dir)

    @staticmethod
    def _size_text(o: DetectedObject) -> str:
        x, y = (o.high - o.low)[:2] * 1000.0
        return f"{x:.0f}×{y:.0f}×{o.height_m * 1000:.0f}mm"

    def _scene_info(self, scene: ScenePerception) -> dict[str, Any]:
        b = scene.basket
        return {
            "num_objects": len(scene.objects),
            "objects": [
                {"id": o.object_id, "label": o.label, "height_cm": round(o.height_m * 100.0, 1), "centroid_m": [round(float(v), 3) for v in o.centroid_left]}
                for o in scene.objects
            ],
            "skipped": [{"label": o.label, "reason": o.reason} for o in scene.skipped],
            "basket_rim_cm": round(b.rim_z_m * 100.0, 1),
            "basket_handle_cm": round(b.handle_max_z_m * 100.0, 1),
            "basket_found": b.found,
            "basket_xy_m": [round(float(v), 3) for v in b.center_xy_m],
        }

    # ---------------------------------------------------------------- 选物体、选抓法、规划
    def choose(self, look: Look, *, prompt: str = "", tried: list[Tried] | None = None) -> tuple[PlannedPickAndPlace | None, list[str]]:
        """按顺序给每个物体找走得通的抓法，返回 (第一个成功的计划, 每个没抓成的物体的原因)。"""
        scene, why = look.scene, []
        if prompt and not scene.prompt_found:
            why.append(f"木板上没找到「{prompt}」")
        if prompt:
            objects = [scene.selected] if scene.prompt_found else []
        else:
            objects = list(scene.objects)
        plan, shown = None, []
        self.step("grasp", "running")
        for obj, target, grasps, before, seconds in self._by_confidence(scene, objects, tried or [], why):
            t1 = time.monotonic()
            plan, stats = self.planner.plan(target, grasps, look.q, look.opening_m, avoid=before.failed if before else None)
            shown = grasps.candidates
            name = f"{obj.label} {self._size_text(obj)}"
            if plan is None:
                why.append(f"{name}：{explain_failure(stats)}{self._cut_hint(obj)}")
                self.log(f"{name} 没有走得通的抓法（{explain_failure(stats)}），统计 {stats}")
                continue
            c = plan.candidate
            self.log(
                f"抓 {name}：{len(shown)} 种抓法里选第 {plan.candidate_index + 1} 种，预计成功率 {c.score * 100:.0f}%，"
                f"夹宽 {c.width_m * 1000:.0f}mm，离障碍最近 {plan.min_obs_clearance_mm:.0f}mm（选抓法 {seconds:.1f}s，规划 {time.monotonic() - t1:.1f}s）"
            )
            scene = target
            break
        self.step("grasp", "done" if plan is not None or not objects else "error")
        self.step("plan", "done" if plan is not None else "error" if objects else "idle")
        overview = render_overview(self.cfg, look.views, scene, shown, plan, look.run_dir / "overview.png")
        summary = None
        if plan is not None:
            summary = {**plan.to_summary(), "ok": True}
        (look.run_dir / "plan_summary.json").write_text(json.dumps(summary or {"ok": False, "why": why}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self.publish(plan=plan, plan_summary=summary, overview=overview)
        return plan, why

    @staticmethod
    def _cut_hint(obj: DetectedObject) -> str:
        return "。它有一部分在相机画面外，往木板中间挪一挪就好抓了" if obj.cut_off else ""

    def _by_confidence(self, scene: ScenePerception, objects: list[DetectedObject], tried: list[Tried], why: list[str]):
        """逐个给出 (物体, 场景, 抓法, 之前失败的记录, 用时)：有把握的先抓，其余按预计成功率从高到低；都不行时，再把挨在一起的当成一个整体来抓。"""
        for group in (objects, _joined(objects)):
            unsure = []
            for obj in group:
                self._check_stop()
                name = f"{obj.label} {self._size_text(obj)}"
                before = next((t for t in tried if t.obj is obj or (_apart(t.obj, obj) < 0.03 and _same_size(t.obj, obj))), None)
                if before is not None and len(before.failed) >= TRIES_PER_OBJECT:
                    why.append(f"{name}：换了 {len(before.failed)} 种抓法都没抓起来{self._cut_hint(obj)}")
                    continue
                t0 = time.monotonic()
                target = retarget(self.cfg, scene, obj)
                grasps = propose_grasps(self.cfg, self.kin, target, obj)
                if not grasps.candidates:
                    why.append(f"{name}：{grasps.reason}{self._cut_hint(obj)}")
                    continue
                item = (obj, target, grasps, before, time.monotonic() - t0)
                if grasps.candidates[0].score >= SURE and before is None:
                    yield item
                else:
                    unsure.append(item)
            yield from sorted(unsure, key=lambda it: -it[2].candidates[0].score * (0.5 if it[3] else 1.0))

    # ---------------------------------------------------------------- 执行
    def execute(self, plan: PlannedPickAndPlace, speed_percent: int) -> Attempt:
        """执行一次抓放。只走规划时检查过的路段；没夹到就原路退回，掉了就从高处绕回去。"""
        if self.open_arm is None:
            raise RobotError("没有连接手臂")
        speed = float(np.clip(speed_percent / 50.0 * 0.55, 0.18, 0.65))
        wp, open_all = plan.waypoints, float(self.cfg.safety["gripper_open_m"])
        if not (self._near(wp["start"], self.cfg.left_arm.park) or self._near(wp["start"], self.cfg.left_arm.look)):
            raise RobotError("规划时左臂不在停靠位，请先点「回停靠位」，再重新规划")
        with self.open_arm(speed_percent) as arm:
            q_now, _ = arm.read()
            if float(np.abs(q_now - wp["start"]).max()) > 0.12:
                raise RobotError("左臂在规划之后被动过，请重新规划")

            self.step("approach", "running")
            got = arm.set_gripper(plan.open_width_m, wait_s=0.65)
            if got < plan.open_width_m - 0.006:
                got = arm.set_gripper(plan.open_width_m, wait_s=1.0)
                if got < plan.open_width_m - 0.006:
                    raise RobotError(f"夹爪没有张开（要 {plan.open_width_m * 1000:.0f}mm，只到 {got * 1000:.0f}mm），请检查夹爪")
            arm.move_to(wp["transit_pick"], max_joint_speed_rad_s=speed, label="到物体上方")
            arm.move_to(wp["pregrasp"], max_joint_speed_rad_s=speed * 0.85, label="预抓位")
            down, up = self._aim(arm, plan)
            short = arm.approach(down, max_joint_speed_rad_s=speed * 0.55)
            touched, note = None, "合到底也没夹到东西"
            if short and self._fingertip_height(arm.read()[0]) > ON_BOARD_M:
                note = "手指提前碰到了东西，没有硬抓"       # 顶着物体合爪，仿真里 9 次只成 1 次，还可能把手指卡进去
            else:
                if self._fingertip_height(plan.approach_path[-1]) < TOUCH_DOWN_M:
                    arm.hold_here()        # 抓薄片时手指是贴着板面的：先卸掉压力再合，免得手指被板面拖住
                touched = arm.close_on_object(float(plan.candidate.width_m))
            if touched is None:
                self.step("approach", "error")
                arm.set_gripper(plan.open_width_m, wait_s=0.6)
                way = [wp["pregrasp"], *down]
                here = int(np.argmin([np.abs(arm.read()[0] - q).max() for q in way]))      # 可能停在半路，只往回走，不再往下压
                arm.move_path(way[: max(here, 1)][::-1], max_joint_speed_rad_s=speed * 0.55, label="原路退出")
                arm.move_to(wp["transit_pick"], max_joint_speed_rad_s=speed * 0.75, label="退回物体上方")
                arm.move_to(wp["home"], max_joint_speed_rad_s=speed * 0.85, label="回到出发的位置")
                self._check_empty(arm)
                self.step("park", "done")
                return Attempt(False, note)
            self.log(f"碰到物体，夹爪读数 {touched * 1000:.1f}mm（预计 {plan.candidate.width_m * 1000:.0f}mm）")
            self.step("approach", "done")

            self.step("lift", "running")
            arm.move_path(up, max_joint_speed_rad_s=speed * 0.65, label="抬起")
            holding, note = arm.still_holding(), "抬起时滑掉了"
            for q in (*plan.carry_via, wp["above_basket"]):
                arm.move_to(q, max_joint_speed_rad_s=speed * 0.75, label="到竹篮上方")
            if holding:
                holding, note = arm.still_holding(), "搬运途中掉了"
            if holding:
                self.step("lift", "done")
                self.step("drop", "running")
                self._let_go(arm, wp, speed)
                self.step("drop", "done")
                note = "已在竹篮里松手"
            else:
                self.step("lift", "error")
            self.step("park", "running")
            arm.move_to(wp["home"], max_joint_speed_rad_s=speed * 0.85, label="回到出发的位置")
            if holding:
                arm.set_gripper(open_all, wait_s=0.3)
            else:
                self._check_empty(arm)
            self.step("park", "done")
        return Attempt(holding, note, touched)

    def _aim(self, arm: Arm, plan: PlannedPickAndPlace) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """停在物体上方时看一眼夹爪：实际位置和计算的差多少，伸下去和抬起时就补多少。看不清就按原计划走。"""
        q, w = arm.read()
        try:
            seen = self.gripper_view.look(self.capture(), q, w, self._last_views)
        except OperatorStopped:
            raise
        except Exception as exc:        # 相机没出图不耽误抓，手臂不能因此停在半路
            self.log(f"看夹爪的照片没拍成（{exc}）。")
            seen = None
        self._check_stop()
        if seen is None or not seen.clear:
            self.log("没看清夹爪，按标定的位置伸下去。")
            return plan.approach_path, plan.lift_path
        off = float(np.linalg.norm(seen.shift))
        if not seen.normal:
            self.log(f"⚠️ 照片里夹爪的位置和计算的差 {off * 1000:.0f}mm，标定可能变了（相机被碰过，或者螺丝松了），请检查。")
            return plan.approach_path, plan.lift_path
        path = np.array([*plan.approach_path, *plan.lift_path])
        T = np.array([self.kin.fk_link6(p) for p in path])
        T[:, :3, 3] -= seen.shift
        moved, ok = self.kin.ik_batch(T, path)
        if not ok.all() or float(np.abs(moved - path).max()) > 0.15:
            self.log(f"夹爪偏了 {off * 1000:.1f}mm，但补不过去，按原计划走。")
            return plan.approach_path, plan.lift_path
        self.log(f"照片里夹爪比计算的偏 {off * 1000:.1f}mm，伸下去时补上。")
        n = len(plan.approach_path)
        return list(moved[:n]), list(moved[n:])

    def _fingertip_height(self, q: np.ndarray) -> float:
        """指尖最低的地方离板面多高。"""
        T = self.kin.fk_link6(q)
        tips = np.array([[x, 0.0, TIP_Z_M] for x in FINGER_X_M])
        return float(self.cfg.height_above_board(tips @ T[:3, :3].T + T[:3, 3]).min())

    def _check_empty(self, arm: Arm) -> None:
        """没抓成、回到高处以后合一下夹爪再张开。合不拢说明东西挂在手指上，不能带着它接着干。"""
        if arm.set_gripper(0.0, wait_s=0.8) >= EMPTY_M:
            raise RobotError("没抓稳，但有东西挂在夹爪上。请把它拿下来，再点「回停靠位」")
        arm.set_gripper(float(self.cfg.safety["gripper_open_m"]), wait_s=0.6)

    def _let_go(self, arm: Arm, wp: dict[str, np.ndarray], speed: float) -> None:
        """在竹篮里松手，退出来以后合一下夹爪：合不拢说明东西还挂在手指上（扎进了纸盒、勾住了挂孔），回去再放一次。"""
        for n in range(3):
            arm.move_to(wp["drop"], max_joint_speed_rad_s=speed * (0.60 if n == 0 else 1.0), label="伸进竹篮")
            arm.set_gripper(float(self.cfg.safety["gripper_open_m"]), wait_s=0.8)
            arm.move_to(wp["retreat_basket"], max_joint_speed_rad_s=speed * (0.75 if n == 0 else 1.0), label="离开竹篮")
            if arm.set_gripper(0.0, wait_s=0.8) < EMPTY_M:
                return
            self.log("松手以后夹爪合不拢，东西还挂在手指上，再放一次。")
        raise RobotError("东西挂在夹爪上掉不下来，左臂停在竹篮上方。请把它拿下来，再点「回停靠位」")

    # ---------------------------------------------------------------- 闭环
    def run(self, *, prompt: str = "", use_sam: bool = True, speed_percent: int = 25, max_attempts: int = 12, only_one: bool = False,
            first: tuple[Look, PlannedPickAndPlace] | None = None) -> Result:
        """抓到木板清空（only_one=True 时抓走一个就停）。first: 已经看过、确认要执行的计划。"""
        try:
            res = self._run(prompt, use_sam, speed_percent, max_attempts, only_one, first)
        except SensingError:
            self._go(self.cfg.left_arm.park, "停靠位", speed_percent)
            raise
        self._go(self.cfg.left_arm.park, "停靠位", speed_percent)
        self.log(f"结束：{res.message}。抓了 {res.attempts} 次，放进竹篮 {res.placed} 个。" + "".join(f"\n  没抓：{w}" for w in res.left))
        return res

    def _run(self, prompt: str, use_sam: bool, speed_percent: int, max_attempts: int, only_one: bool, first: tuple[Look, PlannedPickAndPlace] | None) -> Result:
        def photo() -> Look:
            self._go(self.cfg.left_arm.look, "拍照位", speed_percent)
            return self.look(prompt, use_sam)

        res, tried = Result(), []
        look, plan = first if first is not None else (photo(), None)
        while True:
            self._check_stop()
            if plan is None:
                plan, res.left = self.choose(look, prompt=prompt, tried=tried)
            if plan is None:
                res.message = "木板上没有能抓的物体了" if not res.left else "剩下的抓不了"
                break
            if res.attempts >= max_attempts:
                res.message = f"已经抓了 {max_attempts} 次，先停下"
                break
            res.attempts += 1
            got = self.execute(plan, speed_percent)
            after = photo()
            again = find_again(plan.obj, look.scene, after.scene, got.carried)
            (look.run_dir / "attempt.json").write_text(
                json.dumps({"carried": got.carried, "note": got.note, "touched_mm": None if got.touched_m is None else round(got.touched_m * 1000, 1),
                            "planned_width_mm": round(float(plan.candidate.width_m) * 1000, 1), "still_on_board": again is not None, "checked_in": after.run_dir.name},
                           ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            entry = next((t for t in tried if t.obj is plan.obj or (_apart(t.obj, plan.obj) < 0.03 and _same_size(t.obj, plan.obj))), None)
            if again is not None:
                if entry is None:
                    entry = Tried(again)
                    tried.append(entry)
                entry.failed.append(FailedGrasp.of(plan))
                entry.obj = again
                note = got.note if not got.carried else "手里以为夹住了，但照片里它还在木板上"
                self.log(f"第 {res.attempts} 次没抓成：{note}。" + ("换一种抓法再试。" if len(entry.failed) < TRIES_PER_OBJECT else "这个物体先跳过。"))
            else:
                if entry is not None:
                    tried.remove(entry)
                if got.carried:
                    res.placed += 1
                    self.publish(placed=res.placed)
                    self.log(f"第 {res.attempts} 次抓取成功：照片确认物体已经离开木板。")
                else:
                    res.lost += 1
                    self.log(f"⚠️ {got.note}，照片里木板上也找不到它，可能掉到旁边了，请看一下。")
                if only_one:
                    res.message = "已放进竹篮" if got.carried else "物体不在木板上，也没确认放进竹篮"
                    break
            if only_one and entry is not None and len(entry.failed) >= TRIES_PER_OBJECT:
                res.message = f"换了 {TRIES_PER_OBJECT} 种抓法都没抓起来"
                break
            look, plan = after, None
        return res


__all__ = ["Arm", "Attempt", "Look", "PickPipeline", "Result", "RobotError", "find_again"]

"""合着手指在空木板上轻点几下，量出指尖的真实高度和关节角算出来的差多少。

相机沿视线方向量不准，左臂伸远了又会往下坠，关节角算出来的高度总有几毫米误差；抓矮的东西时，差几毫米就从上面合空了。
碰到木板的那一刻，指尖的真实高度就是 0，算出来是多少，就差多少。
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import numpy as np

from . import RUNS_DIR
from .cameras import CameraView
from .collision import Cloud
from .config import apply
from .kinematics import TIP_Z_M
from .perception import surroundings
from .pipeline import EMPTY_M, FULL_FRAMES, PickPipeline
from .robot_left import RobotError, pace

FILE = RUNS_DIR / "touch.json"
ENOUGH = 3                  # 点到这么多个地方就够了
BARE_M = 0.055              # 周围这么远以内没有东西，才往下点
EDGE_M, EVERY_M = 0.04, 0.045            # 离板边这么远以内不点；隔这么远试一个点
ABOVE_M, BELOW_M = 0.05, 0.025           # 从离板面这么高开始，最多到算出来的板面以下这么深
DOWN_MPS = 0.015            # 往下点的速度
FELT_RAD = 0.005            # 哪个关节跟不上指令差了这么多（0.3°），就是碰到了
USUAL_M = 0.020             # 差得比这还多就不对劲，不采用
SPREAD_M = 0.006            # 几个点之间差得比这还多，也不采用


@dataclasses.dataclass
class Level:
    """指尖实际比关节角算出来的高 lift_m。"""

    lift_m: float
    spots: list[tuple[float, float, float]]          # 每个点：木板坐标 x、y，差多少（米）。空的就不是点出来的，是照着照片估的
    when: str

    @staticmethod
    def saved(path: Path | None = None) -> "Level | None":
        try:
            d = json.loads((path or FILE).read_text(encoding="utf-8"))
            return Level(float(np.clip(d["lift_m"], -USUAL_M, USUAL_M)), list(d.get("spots", [])), str(d.get("when", "")))
        except (OSError, KeyError, TypeError, ValueError):
            return None

    @staticmethod
    def load(path: Path | None = None) -> float:
        got = Level.saved(path)
        return got.lift_m if got is not None else 0.0


class Touch(PickPipeline):
    def level(self) -> Level:
        """转到拍照位 → 认出木板在哪 → 挑空着的地方轻点几下 → 回拍照位。结果存进 runs/touch.json。"""
        self.speed, self.accel = pace(30)
        self.share, self.lift_m = 0.3, 0.0
        q, _ = self.read_pose()
        rig = self.cfg.left_arm
        if not self._near(q, rig.look) and not self._near(q, rig.park):
            raise RobotError("左臂不在原位。先点「左臂回原位」")
        with self.open_arm(30) as arm:
            self._to_look(arm)
            self.see(arm)                        # 木板可能挪过：先认准它在哪，点的位置跟着它走
            q, w = arm.read()
            views = self._wait(self.snap(FULL_FRAMES), arm)
            cloud = surroundings(self.cfg, self.checker, views, q, w)
            arm.fingers(0.0)
            arm.rest(0.9)
            if arm.read()[1] >= EMPTY_M:
                raise RobotError("手指合不到底，中间可能夹着东西。拿掉以后再量")
            found: list[tuple[float, float, float]] = []
            for x, y, down in self._spots(cloud, views["cam_high"]):
                if len(found) == ENOUGH:
                    break
                arm.move(np.array([arm.target(), down[0]]), self.speed, self.accel, label="移到空着的地方上方")
                arm.settle()
                felt = arm.glide(down, self._slowly(down, DOWN_MPS), self.accel, tol_rad=FELT_RAD)
                h = self._fingertip_height(arm.read()[0])
                here = max(1, int(np.argmin(np.abs(down - arm.target()).max(1))))
                arm.move(down[here::-1], self._slowly(down[here::-1], 0.05), self.accel, label="抬起来")
                arm.move(np.array([arm.target(), rig.look]), self.speed, self.accel, label="回拍照位")
                if not felt:
                    self.log(f"在 ({x:.2f}, {y:.2f}) 往下点到 {h * 1000:.0f}mm 还没碰到木板，这个点不算。")
                    continue
                found.append((x, y, -h))
                self.log(f"点到了：算出来离板 {h * 1000:+.1f}mm，实际是 0。")
            arm.spread(float(self.cfg.safety["gripper_open_m"]))
        if len(found) < ENOUGH:
            raise RobotError(f"只点到了 {len(found)} 个地方，不够。把木板中间清空一些，再试一次")
        lifts = np.array([f[2] for f in found])
        lift = float(np.median(lifts))
        if abs(lift) > USUAL_M or np.ptp(lifts) > SPREAD_M:
            raise RobotError(f"几个地方量出来差得太多（{'、'.join(f'{v * 1000:.1f}' for v in lifts)}mm），没有采用。看看木板稳不稳")
        out = Level(lift, found, time.strftime("%Y-%m-%d %H:%M:%S"))
        FILE.parent.mkdir(parents=True, exist_ok=True)
        FILE.write_text(json.dumps(dataclasses.asdict(out), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        up, far = lift >= 0, "、".join(f"{abs(v) * 1000:.1f}" for v in lifts)
        self.log(f"量好了：指尖实际比算出来的{'高' if up else '低'} {abs(lift) * 1000:.1f}mm（{len(lifts)} 次：{far}），以后往下{'多' if up else '少'}伸这么多。")
        return out

    def _spots(self, cloud: np.ndarray, view: CameraView) -> list[tuple[float, float, np.ndarray]]:
        """木板上空着、俯拍看得见、够得着的点（木板坐标 x、y，直着下去的路）。排在前面的几个彼此离得最远。"""
        (x0, x1), (y0, y1) = self.cfg.board["x_range_m"], self.cfg.board["y_range_m"]
        at, near = apply(self.cfg.T_board_left, cloud)[:, :2], Cloud(cloud)
        grid = [(float(x), float(y)) for x in np.arange(x0 + EDGE_M, x1 - EDGE_M + 1e-6, EVERY_M) for y in np.arange(y0 + EDGE_M, y1 - EDGE_M + 1e-6, EVERY_M)]
        rest = [(x, y, way) for x, y in grid if (np.linalg.norm(at - [x, y], axis=1) < BARE_M).sum() <= 3 and self._in_sight(view, x, y) and (way := self._way_down(x, y, near)) is not None]
        out: list[tuple[float, float, np.ndarray]] = []
        while rest:
            others = [o[:2] for o in out] or [tuple(np.mean([r[:2] for r in rest], axis=0))]
            out.append(rest.pop(int(np.argmax([min(np.hypot(r[0] - a, r[1] - b) for a, b in others) for r in rest]))))
        return out

    def _in_sight(self, view: CameraView, x: float, y: float) -> bool:
        """周围 BARE_M 以内都拍到了没有。画面外可能放着东西，看不见，不往那边上点。"""
        a = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        uv = view.project(apply(self.cfg.T_left_board, np.column_stack([x + BARE_M * np.cos(a), y + BARE_M * np.sin(a), np.zeros(16)])))
        return bool(((uv >= 0) & (uv < np.array(view.depth_m.shape[::-1]))).all())

    def _way_down(self, x: float, y: float, cloud: Cloud) -> np.ndarray | None:
        """手竖直朝下，从这个点上方直着下去的关节路径；先要能从拍照位直接转过去，全程不碰东西。"""
        board = self.cfg.T_left_board
        down = -board[:3, 2]
        for turn in np.radians([0, 30, -30, 60, -60, 90]):
            side = board[:3, :3] @ [np.cos(turn), np.sin(turn), 0.0]
            R = np.column_stack([np.cross(side, down), side, down])
            T, path, ref = np.eye(4), [], self.cfg.left_arm.look
            T[:3, :3] = R
            for z in np.arange(ABOVE_M, -BELOW_M - 1e-6, -0.005):
                T[:3, 3] = apply(board, np.array([[x, y, z]]))[0] - TIP_Z_M * down
                r = self.kin.solve_link6(T, q_ref=ref, pos_tol_m=0.001, rot_tol_rad=0.02)
                if r is None or (path and float(np.abs(r[0] - ref).max()) > 0.12):
                    break
                ref = r[0]
                path.append(ref)
            else:
                n = round(ABOVE_M / 0.005) - 1                   # 最后碰到木板的那一段不用查
                if self.checker.check_segment(self.cfg.left_arm.look, path[0], 0.0, cloud=cloud)[0] and self.checker.check_states(np.array(path[:n]), 0.0, cloud=cloud, tight=True)[0].all():
                    return np.array(path)
        return None

    def _slowly(self, path: np.ndarray, mps: float) -> np.ndarray:
        """沿 path 走时指尖每秒走 mps，每个点的关节限速。"""
        tip = np.array([self._tip(q) for q in path])
        far, turn = np.linalg.norm(np.diff(tip, axis=0), axis=1), np.abs(np.diff(path, axis=0)).max(1)
        v = np.minimum(self.speed, mps * turn / np.maximum(far, 1e-6))
        return np.maximum(np.r_[v, v[-1:]], 0.004)

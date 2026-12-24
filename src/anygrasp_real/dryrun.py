"""空跑：不夹东西，把整套动作照着走一遍，量一量最快能多快。

左臂、避障用的点云、规划、走法都是真的，只有要抓的是假想的盒子：手指收到盒子那么宽，就当夹住了。不看照片，黑着灯也能跑。
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np

from .brain import Next, Stage
from .pipeline import FULL_FRAMES, Arm, Got, PickPipeline, Result
from .robot_left import QUICK_M, SQUEEZE_S, RobotError

# 木板坐标 x、y、朝向，长、宽、高。盒子有 10 厘米高，手指停在离板面 3 厘米左右的地方，板上有矮东西也碰不到
BOXES = [(0.37, -0.05, 0.2, 0.05, 0.045, 0.10), (0.30, 0.02, -0.5, 0.05, 0.045, 0.10), (0.23, -0.05, 0.9, 0.05, 0.045, 0.10), (0.36, 0.05, 0.0, 0.05, 0.045, 0.10), (0.23, 0.05, 0.5, 0.05, 0.045, 0.10)]
LOWEST_M = 0.020            # 手指离板面不到这么高，就不走
PHASES = {"go": "伸过去", "aim": "看一眼夹爪", "down": "伸下去", "close": "合手指", "carry": "搬到竹篮", "drop": "松手、拍照", "wait": "等下一个算好"}


class DryRun(PickPipeline):
    def __init__(self, *args: Any, log: Callable[[str], None] = print, **kw: Any) -> None:
        def say(m: str) -> None:             # 没有真的夹东西，别说碰到了、抓成了
            if not any(w in m for w in ("碰到物体", "抓取成功", "结束：", "重新认一遍")):
                log(re.sub(r"抓\S+物体 (\S+)：预计成功率 \d+%，", r"空抓一个 \1 的盒子：", m))

        super().__init__(*args, log=say, **kw)

    boxes: list[tuple[float, ...]] = []
    laps: list[dict[str, float]] = []
    lag: float = 0.0

    def measure(self, speed_percent: int, count: int) -> Result:
        self.boxes, self.laps, self.lag = BOXES[:count], [], 0.0
        res = self.run(speed_percent=speed_percent, max_attempts=count)
        if self.laps:
            each = [sum(lap.values()) for lap in self.laps]
            mean = {name: float(np.mean([lap.get(key, 0.0) for lap in self.laps])) for key, name in PHASES.items()}
            self.log(f"空跑 {len(each)} 个，速度 {speed_percent}%：平均 {np.mean(each):.1f} 秒一个（{'、'.join(f'{t:.1f}' for t in each)}）。其中" + "，".join(f"{n} {t:.1f}" for n, t in mean.items()) + f" 秒。关节最多落后指令 {self.lag:.1f}°。")
        return res

    def see(self, arm: Arm | None = None, **_: Any) -> Stage:
        self._check_stop()
        self.step("capture", "running")
        q, opening = arm.read() if arm is not None else self.read_pose()
        views = self._wait(self.snap(FULL_FRAMES), arm)
        self.step("capture", "done")
        self.step("perceive", "running")
        stage: Stage = self._wait(self.mind.ask("imagine", views, q, opening, self.boxes), arm)
        self.boxes = []                      # 走完以后再看一遍，就没有要抓的了
        self.publish(stage=stage, photo=views["cam_high"].rgb_bgr)
        self.step("perceive", "done")
        return stage

    def _check_light(self) -> None:
        pass

    def _unchanged(self, arm: Arm, known: Stage | None) -> bool:
        return False

    def _grasp(self, arm: Arm, plan: Any, last: Got | None, run_dir: Any) -> Got:
        low = min(self._fingertip_height(q) for q in plan.approach_path)
        if low < LOWEST_M:
            raise RobotError(f"空跑停下了。手指会离木板太近（{low * 1000:.0f}mm），怕碰到板上的东西")
        return super()._grasp(arm, plan, last, run_dir)

    @staticmethod
    def _close(arm: Arm, width_m: float) -> float | None:
        arm.fingers(max(0.0, width_m - QUICK_M))
        arm._wait_fingers()
        arm.rest(SQUEEZE_S)
        return arm.read()[1]

    def _note(self, run_dir: Any, nxt: Next, got: Got, arm: Arm) -> None:
        super()._note(run_dir, nxt, got, arm)
        self.laps.append({name: t - before for (_, before), (name, t) in zip(self._marks[:-1], self._marks[1:])})
        self.lag = max(self.lag, float(np.degrees(arm.worst_lag)))

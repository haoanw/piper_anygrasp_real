"""离线验证：手臂总是落后指令一截，越快越多，不能当成撞到东西；真的被挡住了，要很快停下。"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real.robot_left import HZ, Moves, pace  # noqa: E402

FAR = np.radians([90.0, 20, -20, 60, 40, 80])


class Lagging(Moves):
    """跟真机一样：先迟 0.06 秒，再慢慢跟上。wall: 第一个关节走到这么多就被挡住，再也过不去。"""

    def __init__(self, follow_s: float, wall: float = np.inf) -> None:
        super().__init__()
        self.q, self.w, self.wall, self.a, self.steps = np.zeros(6), 0.09, wall, 1.0 / (follow_s * HZ), 0
        self._last_cmd, self._grip_target_m, self.sent = np.zeros(6), 0.09, [np.zeros(6)] * 4

    def read(self):
        return self.q.copy(), self.w

    def _check_stop(self) -> None:
        pass

    def hold_here(self) -> None:
        self._last_cmd = self.q.copy()

    def _tick(self, q):
        self.steps += 1
        self._last_cmd = np.array(q)
        self.sent = [*self.sent[1:], self._last_cmd]
        self.q = self.q + self.a * (self.sent[0] - self.q)
        self.q[0] = min(self.q[0], self.wall)
        return self.read()


@pytest.mark.parametrize("percent", [25, 50, 75, 100])
def test_lagging_behind_is_not_a_collision(percent):
    speed, accel = pace(percent)
    arm = Lagging(0.09)
    assert arm.glide(np.array([np.zeros(6), FAR]), speed, accel, tol_rad=0.05) == 0.0
    assert np.degrees(arm.worst_lag) > {25: 3, 50: 7, 75: 11, 100: 14}[percent]         # 落后得比原来的界限还多，也没有误停


@pytest.mark.parametrize("percent", [25, 100])
def test_blocked_stops_soon(percent):
    speed, accel = pace(percent)
    arm = Lagging(0.09, wall=np.radians(45))
    assert arm.glide(np.array([np.zeros(6), FAR]), speed, accel) > 0.0
    touched = next(i for i, row in enumerate(arm.trace) if row[6] > np.radians(44.9))
    assert (len(arm.trace) - touched) / HZ < 0.35                                          # 碰到以后不到 0.35 秒就停

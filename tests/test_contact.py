"""离线验证：手臂总是落后指令一截，越快越多，不能当成撞到东西；真的被挡住了，要很快停下。再短的路也很快走完。"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.motion import timed  # noqa: E402
from anygrasp_real.robot_left import HZ, LOADED, Moves, pace  # noqa: E402

FAR = np.radians([90.0, 20, -20, 60, 40, 80])


class Lagging(Moves):
    """跟真机一样：先迟 0.06 秒，再慢慢跟上。wall: 第一个关节走到这么多就被挡住，再也过不去。"""

    def __init__(self, follow_s: float, wall: float = np.inf, wrist_accel: float = np.inf) -> None:
        super().__init__()
        self.wrist_accel, self.wrist_v = wrist_accel, 0.0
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
        before = self.q[5]
        self.q = self.q + self.a * (self.sent[0] - self.q)
        most = self.wrist_accel / HZ                       # 手腕夹着重东西：加速、反转都慢
        self.wrist_v = float(np.clip((self.q[5] - before) * HZ, self.wrist_v - most, self.wrist_v + most))
        self.q[5] = before + self.wrist_v / HZ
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
    assert (len(arm.trace) - touched) / HZ < 0.40                                          # 碰到以后不到 0.4 秒就停


@pytest.mark.parametrize("wrist_accel", [3.6, 4.5, 6.0])
def test_heavy_thing_in_a_turning_wrist_is_not_a_collision(wrist_accel):
    """2026-12-24 22:49 真机上误停过：夹着黑色零件，手腕转过去又马上转回来，跟不上，落后了 27°。"""
    speed, accel = pace(100)
    path = np.array([np.zeros(6), np.radians([0.0, 0, 0, 0, 0, 70]), np.radians([-25.0, 0, 0, 0, 0, -20])])
    assert Lagging(0.09, wrist_accel=wrist_accel).glide(path, speed, accel, weight=LOADED) == 0.0
    assert Lagging(0.09, wrist_accel=3.6).glide(path, speed, accel) > 0.0                   # 不放慢就会误停


@pytest.mark.parametrize("percent", [25, 100])
@pytest.mark.parametrize("far", [1e-7, 1e-5, 1e-3, 5e-3, 0.02, 0.024])
def test_a_tiny_move_ends_soon(percent, far):
    """2026-12-24 22:49 真机上卡住过：已经在原位时又回一次原位，零点几度的路算出来要走几十分钟。"""
    speed, accel = pace(percent)
    motion = timed(np.array([np.zeros(6), [far, 0, 0, 0, 0, -far / 2]]), speed, accel)
    assert motion.seconds < 0.5 and np.allclose(motion.at(motion.seconds), [far, 0, 0, 0, 0, -far / 2], atol=1e-9)


def test_the_wrist_is_never_asked_to_turn_further_than_it_can():
    """2026-12-24 23:42 真机上误停过：要第 6 关节转到 176°，它转到 172° 就到头了，差的 4° 被当成碰到了东西。"""
    rig = load_bench_config().left_arm
    assert np.degrees(rig.plan_upper[5]) < 171 and np.degrees(rig.plan_lower[5]) > -171

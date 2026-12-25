"""离线验证：搬去竹篮的路上，只凭手指的读数看出东西还在不在手里、掉在哪。不连相机，不打开 CAN。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real.brain import Glance  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.motion import rounded, timed  # noqa: E402
from anygrasp_real.kinematics import PiperKinematics, TIP_Z_M  # noqa: E402
from anygrasp_real.pipeline import PickPipeline  # noqa: E402
from anygrasp_real.robot_left import HZ, SQUEEZE_M, Moves, RobotError, pace  # noqa: E402

CFG = load_bench_config()
SPEED, ACCEL = pace(100)
GRASP = CFG.left_arm.look * [0, 1, 1, 1, 1, 1]
LIFT = GRASP + np.radians([0, -10, 5, 0, 0, 0])
DROP = LIFT + np.radians([-110, 0, 0, 0, 0, 0])
T = PiperKinematics(CFG.left_arm).fk_link6(DROP)
TIP = T[:3, 3] + TIP_Z_M * T[:3, 2]
PLAN = SimpleNamespace(way_to_basket=[GRASP, LIFT, DROP], way_corners=[0.1], drop=DROP, basket=(TIP[:2], 0.146, TIP[2] - 0.13))        # 在篮口正中松手，指尖比篮沿高 13 厘米
SECONDS = timed(rounded(PLAN.way_to_basket, PLAN.way_corners), SPEED, ACCEL).seconds
WIDE = 0.060


class Hand(Moves):
    """手臂完全跟得上指令。手指收到 size(过了几秒) 这么宽，就被夹着的东西挡住；empty 是空手合到底时的读数。"""

    def __init__(self, size, empty: float = 0.0) -> None:
        super().__init__()
        self.size, self.empty, self.t, self.q, self.w = size, empty, 0.0, GRASP.copy(), size(0.0)
        self._last_cmd, self._grip_target_m, self._holding = self.q, max(0.0, self.w - SQUEEZE_M), True

    def read(self):
        return self.q.copy(), self.w

    def _check_stop(self) -> None:
        pass

    def _tick(self, q):
        self.t += 1.0 / HZ
        self.q = self._last_cmd = np.array(q)
        self.w += float(np.clip(max(self._grip_target_m, self.size(self.t), self.empty) - self.w, -0.14 / HZ, 0.14 / HZ))
        return self.read()


def carry(size, empty: float = 0.0):
    hand = Hand(size, empty)
    pipe = PickPipeline(CFG, snap=None, mind=None, read_pose=hand.read, new_run_dir=None)
    pipe.speed, pipe.accel = SPEED, ACCEL
    return *pipe._carry(hand, PLAN, WIDE), hand


def slips(share: float):
    """路走到几成（按时间）的时候，东西从手里滑出去。"""
    return lambda t: WIDE if t < share * SECONDS else 0.0


def test_held_all_the_way_costs_no_extra_time():
    there, fell, hand = carry(lambda t: WIDE)
    assert there and not fell and hand.t < SECONDS + 0.05
    np.testing.assert_allclose(hand.q, DROP, atol=1e-6)


@pytest.mark.parametrize("narrower", [0.010, 0.025])
def test_something_soft_gives_way_slowly_but_is_still_held(narrower):
    there, fell, hand = carry(lambda t: WIDE - narrower * min(1.0, t / SECONDS))
    assert there and not fell and np.allclose(hand.q, DROP, atol=1e-6)


def test_turning_in_the_hand_is_not_losing_it():
    there, fell, hand = carry(lambda t: WIDE if t < 0.1 * SECONDS else 0.040)
    assert there and not fell and np.allclose(hand.q, DROP, atol=1e-6)


@pytest.mark.parametrize("empty", [0.0, 0.003])          # 真机空手合到底，读数也不一定是 0
def test_lost_at_the_start_turns_back(empty):
    there, _, hand = carry(slips(0.1), empty)
    assert not there and np.abs(hand.q - DROP).max() > np.radians(30)


@pytest.mark.parametrize("empty", [0.0, 0.003])
def test_lost_halfway_is_not_in_the_basket(empty):
    there, fell, _ = carry(slips(0.45), empty)
    assert there and fell


@pytest.mark.parametrize("empty", [0.0, 0.003])
def test_slipping_out_right_above_the_basket_still_lands_in_it(empty):
    there, fell, _ = carry(slips(0.93), empty)           # 到的时候手指还没合拢，读数只比夹着时窄一点
    assert there and not fell


@pytest.mark.parametrize("share,inside", [(0.45, False), (0.93, True)])
def test_turning_first_and_slipping_later_counts_from_the_slip(share, inside):
    there, fell, _ = carry(lambda t: WIDE if t < 0.1 * SECONDS else 0.053 if t < share * SECONDS else 0.0)
    assert there and fell != inside


def test_turning_a_lot_and_then_slipping_out_is_noticed_twice():
    there, fell, _ = carry(lambda t: WIDE if t < 0.1 * SECONDS else 0.040 if t < 0.7 * SECONDS else 0.0)         # 中间停下来确认过，所以这时候才走了一小半
    assert there and fell


# ---------------------------------------------------------------- 手指张不开
class StuckHand(Hand):
    """手指最多张到 7 cm。"""

    def _tick(self, q):
        q, w = super()._tick(q)
        self.w = min(w, 0.070)
        return self.read()


def test_fingers_that_cannot_open_give_up_once_then_ask_for_help():
    hand = StuckHand(lambda t: 0.0)
    pipe = PickPipeline(CFG, snap=None, mind=None, read_pose=hand.read, new_run_dir=None)
    pipe.speed, pipe.accel, pipe.share, pipe._jammed, pipe._marks = SPEED, ACCEL, 1.0, False, [("", 0.0)]
    plan = SimpleNamespace(go=[LIFT], go_corners=[], open_width_m=0.090)
    got = pipe._grasp(hand, plan, None, None)
    assert not got.carried and got.touched_m is None and "张不开" in got.note
    with pytest.raises(RobotError, match="夹爪张不开"):
        pipe._grasp(hand, plan, None, None)


@pytest.mark.parametrize("hair", [0.0, 1e-9, 5e-6, 9e-6])
def test_checking_the_hand_always_ends(hair):
    hand = Hand(lambda t: 0.0)
    hand._grip_target_m = 0.008 + hair                       # 每次往里收 4 mm，正好剩下一丝
    begin = hand.t
    assert not hand.still_holding() and hand.t - begin < 1.0


# ---------------------------------------------------------------- 松手
@pytest.mark.parametrize("held, wide, proof, sure", [
    (0.0058, 0.0545, Glance(True, True), True), (0.0036, 0.0706, Glance(False, False, "原来的地方还有东西"), False),      # 今晚真机上的软玩具
    (0.0016, 0.0300, Glance(True, True), False), (0.0401, 0.0490, Glance(True, True), True), (0.0800, 0.0840, Glance(True, True), True),
])
def test_lets_go_as_wide_as_the_thing_really_is(held, wide, proof, sure, tmp_path):
    asked, hand = [], Hand(lambda t: held)
    hand.w = held
    pipe = PickPipeline(CFG, snap=lambda n: {"cam_high": None}, mind=SimpleNamespace(ask=lambda what, *a: (asked.append((*a, hand.w)), proof)[1]), read_pose=None, new_run_dir=None)
    pipe._wait, pipe._save, pipe._carry, pipe._marks = lambda x, arm=None: x, lambda *a, **k: None, lambda *a: (True, False), [("", 0.0)]
    plan = SimpleNamespace(candidate=SimpleNamespace(width_m=wide), drop=GRASP)
    hand.size = lambda t: 0.0                                # 松开以后不挡手指
    got = pipe._deliver(hand, SimpleNamespace(plan=plan, id=7), held, None, tmp_path)
    assert hand.w >= min(max(held + 0.009, wide), 0.095) - 0.002 and hand._grip_target_m >= min(wide + 0.010, 0.095) - 1e-9      # 张得比它本来还宽，才算松开了
    assert got.carried and got.sure == sure
    assert (got.glance is None) == (held < 0.003) and all(firm == (held >= 0.008) for *_, firm, _ in asked)

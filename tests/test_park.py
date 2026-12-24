"""离线验证：从断电趴着的姿势接管、起身、回原位，和"现在为什么不能动"。不连相机，不打开 CAN。

用法：.venv/bin/python -m pytest -q tests
"""

import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real import pipeline, robot_left  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.pipeline import PickPipeline  # noqa: E402
from anygrasp_real.robot_left import OperatorStopped, RobotError, SafeLeftArm  # noqa: E402
from anygrasp_real.web.arm_watcher import FRAMES, LeftArmWatcher  # noqa: E402

CFG = load_bench_config()
RIG = CFG.left_arm
ASLEEP = RIG.raw_to_model(np.radians([-0.03, -1.83, 1.79, -3.84, 24.56, 22.09]))        # 真机断电趴着的读数（2026-12-24），关节 2、3 在限位外面
HALFWAY = np.radians([10.0, 60.0, -60.0, 0.0, 20.0, 0.0])
LO, HI = RIG.joint_limits.T


# ---------------------------------------------------------------- 限位
def test_sagged_pose_is_pulled_inside():
    q = RIG.inside(ASLEEP)
    assert np.all(q > LO) and np.all(q < HI) and np.abs(q - ASLEEP).max() < np.radians(3.0)
    np.testing.assert_allclose(RIG.inside(RIG.park), RIG.park)


@pytest.mark.parametrize("joint,deg", [(0, 175.0), (1, -12.0), (2, 12.0), (4, np.nan)])
def test_impossible_reading_is_refused(joint, deg):
    q = ASLEEP.copy()
    q[joint] = np.radians(deg)
    with pytest.raises(ValueError, match="左臂的读数不"):
        RIG.inside(q)


def test_only_the_powered_off_pose_counts_as_folded():
    assert RIG.folded(ASLEEP)
    assert not any(RIG.folded(q) for q in (RIG.look, HALFWAY))


# ---------------------------------------------------------------- 接管
class FakeArm:
    """假的手臂：上电以后跟着目标走。记下每次发了什么。"""

    def __init__(self, q, teach=0, stuck=False):
        self.q, self.w, self.sent, self.speeds, self.on, self.stuck, self._send_commands = q.copy(), 0.068, [], [], False, stuck, False
        status = SimpleNamespace(msg=SimpleNamespace(teach_status=teach, ctrl_mode=2 if teach else 0))
        self._robot = SimpleNamespace(get_arm_status=lambda: status, set_speed_percent=self.speeds.append, enable=self._enable)

    def _enable(self):
        assert self.sent, "还没定好目标就上电，手臂会往以前的目标跑"
        self.on = True
        return True

    def _enable_gripper(self):
        pass

    def check_status(self):
        pass

    def read(self):
        return self.q.copy(), self.w

    def command(self, q, grip, safety):
        assert self._send_commands
        self.sent.append(np.array(q))
        if self.on and not self.stuck:
            self.q += 0.4 * (q - self.q)


def take_over(fake, stopped=False, monkeypatch=None):
    arm = object.__new__(SafeLeftArm)
    robot_left.Moves.__init__(arm)
    event = threading.Event()
    if stopped:
        event.set()
    arm.rig, arm.moves, arm.speed_percent, arm._arm, arm._due, arm._stop_flag, arm._stop_event, arm._last_cmd = RIG, True, 80, fake, 0.0, False, event, None
    arm._safety = SimpleNamespace(limit_step=lambda q, prev: (q, float(np.abs(q - prev).max())))
    arm._take_over()
    return arm


def test_takes_over_from_the_powered_off_pose_slowly():
    fake = FakeArm(ASLEEP)
    take_over(fake)
    assert all(np.all(q >= LO) and np.all(q <= HI) for q in fake.sent), "发出过限位外面的目标"
    assert fake.speeds == [robot_left.WAKE_PERCENT, 80]              # 先慢慢抬，到了再恢复
    assert np.abs(fake.q - RIG.inside(ASLEEP)).max() < 0.01


def test_normal_takeover_does_not_move():
    fake = FakeArm(RIG.park)
    take_over(fake)
    np.testing.assert_allclose(fake.q, RIG.park, atol=1e-6)
    assert fake.speeds == [80]


@pytest.mark.parametrize("kw,stopped,error,text", [
    ({"teach": 1}, False, RobotError, "拖动示教"),
    ({}, True, OperatorStopped, "没有动"),
])
def test_refuses_before_sending_anything(kw, stopped, error, text):
    fake = FakeArm(ASLEEP, **kw)
    with pytest.raises(error, match=text):
        take_over(fake, stopped)
    assert not fake.sent and not fake.on


def test_says_so_when_it_cannot_get_up():
    with pytest.raises(RobotError, match="抬不起来"):
        take_over(FakeArm(ASLEEP, stuck=True))


# ---------------------------------------------------------------- 从现在的地方怎么走
FAR_AWAY = np.random.default_rng(0).uniform([0.60, 0.30, 0.0], [0.70, 0.40, 0.1], (200, 3))


def pipe_at(q, width, monkeypatch, cloud=FAR_AWAY):
    monkeypatch.setattr(pipeline, "surroundings", lambda *a: cloud)
    return PickPipeline(CFG, snap=lambda n: SimpleNamespace(result=dict), mind=None, read_pose=lambda: (q.copy(), width), new_run_dir=Path, save_photos=False, log=lambda m: None)


@pytest.mark.parametrize("goal", ["park", "look"])
def test_gets_up_directly_when_nothing_is_near(goal, monkeypatch):
    out = pipe_at(ASLEEP, 0.068, monkeypatch)._way_out(getattr(RIG, goal))
    assert not out.keep and len(out.route) == 1
    np.testing.assert_allclose(out.route[-1], getattr(RIG, goal))


def test_does_not_sweep_through_something(monkeypatch):
    """去拍照位的路上横着一个东西：不能直接转过去。"""
    pipe = pipe_at(ASLEEP, 0.068, monkeypatch)
    middle = 0.5 * (RIG.inside(ASLEEP) + RIG.look)
    block = pipe.checker.arm_points(middle, 0.068)["finger_l"][:40]
    pipe = pipe_at(ASLEEP, 0.068, monkeypatch, np.vstack([FAR_AWAY, block]))
    try:
        assert len(pipe._way_out(RIG.look).route) > 1
    except RobotError as exc:
        assert "安全的路线" in str(exc)


@pytest.mark.parametrize("q,width,keep", [(HALFWAY, 0.03, True), (HALFWAY, 0.095, False), (ASLEEP, 0.068, False), (RIG.park, 0.03, False)])
def test_keeps_hold_only_when_something_may_be_in_the_hand(q, width, keep, monkeypatch):
    assert pipe_at(q, width, monkeypatch).may_hold(q, width) == keep


# ---------------------------------------------------------------- 现在为什么不能动
class QuietWatcher(LeftArmWatcher):
    def _run(self):
        pass


@pytest.mark.parametrize("mode,status,teach,age,title", [
    (0, 0, 0, 0.0, None),                      # 断电趴着：可以直接开始
    (1, 0, 2, 0.0, None),                      # 示教已经结束
    (1, 3, 0, 0.0, None),                      # 上一个目标在奇异点：不影响
    (2, 11, 1, 0.0, "左臂在拖动示教"),
    (1, 1, 0, 0.0, "左臂急停了"),
    (1, 7, 0, 0.0, "左臂撞到东西"),
    (1, 14, 0, 0.0, "左臂报警"),
    (1, 0, 0, 5.0, "左臂没有连上"),
])
def test_trouble_in_plain_words(mode, status, teach, age, title):
    w = QuietWatcher(RIG)
    w._raw_deg[:], w._gripper_mm = np.degrees(RIG.model_to_raw(ASLEEP)), 67.9
    w._ctrl_mode, w._arm_status, w._teach_status = mode, status, teach
    w._last_seen = dict.fromkeys(FRAMES, time.monotonic() - age)
    got = w.trouble()
    assert got is None if title is None else got["title"].startswith(title) and got["todo"]
    assert w.snapshot()["pose"] == ("none" if age else "folded")

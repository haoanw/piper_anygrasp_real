"""离线验证：没在抓的时候，网页什么时候自己重新认一遍木板。"""

import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real.brain import Glance  # noqa: E402
from anygrasp_real.web.server import GraspController  # noqa: E402

SAME, CHANGED, HAND = Glance(True, True), Glance(False, False, "木板上多出了东西"), Glance(False, False, "有东西伸到木板上方了", hand=True)


def recognised(looks: list[Glance]) -> list[int]:
    """依次看这几眼，返回看到第几眼的时候重新认了一遍。"""
    looks, when, done = list(looks), [], lambda x: SimpleNamespace(result=lambda: x)
    c = GraspController.__new__(GraspController)
    c._lock, c._stage, c._unclear, c._changed, c._calm, c._last_pose, c._reached = threading.Lock(), SimpleNamespace(hidden=0.0), False, 0, 0.0, np.zeros(6), False
    c.watcher = SimpleNamespace(current_q_model=lambda: (np.zeros(6), 0.095))
    c.cameras = SimpleNamespace(status=lambda: {"cam_high": {"open": True}}, snap=lambda n: done({"cam_high": SimpleNamespace(rgb_bgr=None)}))
    c.mind = SimpleNamespace(ask=lambda what, *a, **k: done(looks[n] if what == "glance" else "认出来的"))
    c._publish = lambda **k: when.append(n)
    for n in range(len(looks)):
        c._peek()
    return when


def test_a_quiet_board_is_left_alone():
    assert recognised([SAME] * 6) == []


def test_a_change_must_be_seen_twice():
    assert recognised([SAME, CHANGED, SAME, SAME]) == [] and recognised([SAME, CHANGED, CHANGED, SAME, SAME]) == [2]


def test_a_hand_that_was_there_is_reason_enough():
    assert recognised([SAME, HAND, HAND, HAND]) == []                       # 手还在，等它拿开
    assert recognised([SAME, HAND, HAND, SAME, SAME, SAME, SAME]) == [4]    # 放的东西太薄，看着没变，也重新认一遍，只认一遍

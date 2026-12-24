"""离线验证：一个物体试够 3 次就先跳过，说清楚原因；人再点一次开始、或者把它挪了地方，就重新给机会。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real.brain import TRIES_PER_OBJECT, Brain  # noqa: E402
from anygrasp_real.perception import DetectedObject  # noqa: E402

RNG = np.random.default_rng(1)


def thing_at(x: float, y: float, cut: bool = False) -> DetectedObject:
    """木板坐标 (x, y) 处一个 6×4×5 厘米的盒子；画面上 1 像素当 1 毫米。cut: 有一部分在画面外。"""
    pts = RNG.uniform([-0.03, -0.02, 0.0], [0.03, 0.02, 0.05], (800, 3)) + [x, y, 0.0]
    mask = np.zeros((480, 640), bool)
    u, v = int(x * 1000), int(y * 1000)
    mask[v - 20 : v + 20, 0 if cut else u - 30 : u + 30] = True
    return DetectedObject(0, "", 1.0, pts, mask, (u - 30, v - 20, u + 30, v + 20), np.eye(4))


class Bench:
    """只有认物体编号、记账的那一半，不拍照也不规划。"""

    def __init__(self) -> None:
        self.brain = b = Brain.__new__(Brain)
        view = SimpleNamespace(rgb_bgr=np.full((480, 640, 3), 90, np.uint8))
        b.scene = SimpleNamespace(views_board={"cam_high": view}, robot_mask_high=np.zeros((480, 640), bool))
        b.things, b._ids, b._taken, b._ahead, b._coming = [], 0, 0, None, None

    def look(self, *objects: DetectedObject, tried=None, idle=False) -> list[dict]:
        self.brain._who_is_who(list(objects), tried, idle)
        return self.brain.listed()

    def miss(self, number: int, times: int = TRIES_PER_OBJECT) -> int:
        for _ in range(times):
            plan = SimpleNamespace(candidate=SimpleNamespace(tip_left=np.zeros(3), closing=np.zeros(3), approach=np.zeros(3)), obj=self.brain.things[0].obj)
            n = self.brain.missed(number, plan)
        return n


def test_skipped_after_three_but_still_choosable():
    bench = Bench()
    (one,) = bench.look(thing_at(0.30, 0.20, cut=True), idle=True)
    assert bench.miss(one["id"]) == TRIES_PER_OBJECT
    nxt = bench.brain.next([np.zeros(6)])
    assert nxt.plan is None and not nxt.why and "没抓起来" in nxt.notes[one["id"]] and "往木板中间挪" in nxt.notes[one["id"]]
    (now,) = bench.brain.listed()
    assert now["state"] == "free" and now["note"] == nxt.notes[one["id"]]          # 网页上还能选它


def test_a_new_start_gives_new_tries_and_remembers_the_bad_grasps():
    bench = Bench()
    (one,) = bench.look(thing_at(0.30, 0.20), idle=True)
    bench.miss(one["id"])
    bench.brain.again()
    t = bench.brain.things[0]
    assert t.tries == 0 and not t.note and len(t.failed) == TRIES_PER_OBJECT


def test_moved_by_a_person_starts_from_zero():
    bench = Bench()
    (one,) = bench.look(thing_at(0.20, 0.20, cut=True), idle=True)
    bench.miss(one["id"])
    (still,) = bench.look(thing_at(0.202, 0.20, cut=True), idle=True)
    assert still["id"] == one["id"] and still["note"]                               # 没挪：原因还写着
    (moved,) = bench.look(thing_at(0.27, 0.22), idle=True)
    assert moved["id"] == one["id"] and not moved["note"] and not bench.brain.things[0].failed


def test_knocked_over_by_the_arm_still_counts():
    bench = Bench()
    (one,) = bench.look(thing_at(0.20, 0.20), idle=True)
    bench.miss(one["id"], 2)
    (now,) = bench.look(thing_at(0.25, 0.22), tried=(one["id"], False))
    assert now["id"] == one["id"] and bench.miss(one["id"], 1) == TRIES_PER_OBJECT

"""离线验证：一个物体试够 3 次就先跳过，说清楚原因；人再点一次开始、或者把它挪了地方，就重新给机会。没抓走却不见了的，也要记着。"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real import brain as B  # noqa: E402
from anygrasp_real.brain import TRIES_PER_OBJECT, Brain  # noqa: E402
from anygrasp_real.grasp import Proposals  # noqa: E402
from anygrasp_real.perception import DetectedObject  # noqa: E402

RNG = np.random.default_rng(1)


def thing_at(x: float, y: float, cut: bool = False, size: float = 1.0) -> DetectedObject:
    """木板坐标 (x, y) 处一个 6×4×5 厘米的盒子；画面上 1 像素当 1 毫米。cut: 有一部分在画面外。size: 只看得见这么大一块。"""
    pts = RNG.uniform([-0.03 * size, -0.02 * size, 0.0], [0.03 * size, 0.02 * size, 0.05 * size], (800, 3)) + [x, y, 0.0]
    mask = np.zeros((480, 640), bool)
    u, v, a, b = int(x * 1000), int(y * 1000), int(30 * size), int(20 * size)
    mask[v - b : v + b, 0 if cut else u - a : u + a] = True
    return DetectedObject(0, "", 1.0, pts, mask, (u - 30, v - 20, u + 30, v + 20), np.eye(4))


class Bench:
    """只有认物体编号、记账的那一半，不拍照也不规划。"""

    def __init__(self) -> None:
        self.brain = b = Brain.__new__(Brain)
        view = SimpleNamespace(rgb_bgr=np.full((480, 640, 3), 90, np.uint8))
        b.scene = SimpleNamespace(views_board={"cam_high": view}, robot_mask_high=np.zeros((480, 640), bool))
        b.things, b.unseen, b._ids, b._taken, b._ahead, b._coming = [], [], 0, 0, [], None

    def look(self, *objects: DetectedObject, tried=None, idle=False) -> list[dict]:
        self.fate, _, self.missing = self.brain._who_is_who(list(objects), tried, idle)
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


@pytest.mark.parametrize("cut, score, goes", [(True, 0.4, False), (True, 0.9, True), (False, 0.4, True)])
def test_half_seen_things_are_only_taken_when_sure(monkeypatch, cut, score, goes):
    """有一截在画面外、把握又不大的：不去碰它，说清楚往哪挪。拍全了的，把握不大也试一试。"""
    b = (bench := Bench()).brain
    (one,) = bench.look(thing_at(0.30, 0.20, cut=cut), idle=True)
    assert one["edge"] == ("左" if cut else "")
    b.cfg, b.kin, b.pretend, b._crew, b.scene.solid = None, None, False, ThreadPoolExecutor(1), lambda cfg: None
    monkeypatch.setattr(B, "_work", lambda *_: Proposals([SimpleNamespace(worth=score, score=score)], np.zeros((1, 3))))
    why: dict[int, str] = {}
    assert [t.id for (t,), *_ in b._in_turn(None, b.things, b.things, None, [np.zeros(6)], why)] == ([one["id"]] if goes else [])
    assert goes != ("画面左边" in why.get(one["id"], "") and "往木板中间挪" in why[one["id"]])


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


def test_rolled_away_is_known_by_its_color():
    bench = Bench()
    (one,) = bench.look(thing_at(0.20, 0.20), idle=True)
    bench.brain.scene.views_board["cam_high"].rgb_bgr[:, 320:] = 200
    near, far = thing_at(0.36, 0.25, size=0.4), thing_at(0.10, 0.40, size=0.4)               # 都离得远，又都只露出一小块
    now = {round(o["at"][0]) > 320: o["id"] for o in bench.look(near, far, tried=(one["id"], False))}
    assert now[False] == one["id"] != now[True]


def test_knocked_off_the_board_is_missed():
    bench = Bench()
    one, two = bench.look(thing_at(0.16, 0.20), thing_at(0.30, 0.20))
    assert not bench.missing
    bench.look(thing_at(0.16, 0.20))
    assert bench.missing == [two["id"]]
    again = bench.look(thing_at(0.16, 0.20), thing_at(0.30, 0.20))            # 只是一次没认出来：还是原来的编号
    assert [o["id"] for o in again] == [one["id"], two["id"]] and not bench.missing
    bench.look(thing_at(0.16, 0.20), idle=True)                               # 不在抓的时候少了，是人拿走的
    assert not bench.missing


def test_hidden_or_covered_is_not_missed():
    bench = Bench()
    bench.look(thing_at(0.16, 0.20), thing_at(0.30, 0.20))
    bench.brain.scene.robot_mask_high[:, 260:] = True
    bench.look(thing_at(0.16, 0.20))
    assert not bench.missing


def test_slipped_away_or_landed_somewhere_else():
    small, other, big = thing_at(0.36, 0.25, size=0.4), thing_at(0.40, 0.40, size=0.4), thing_at(0.36, 0.25, size=2.0)
    for seen, fate in (([], "gone"), ([small], "left"), ([small, other], "new"), ([big], "gone")):           # 大得多的，是别的东西
        bench = Bench()
        (one,) = bench.look(thing_at(0.20, 0.20))
        bench.brain.scene.views_board["cam_high"].rgb_bgr[:, 320:] = 200
        bench.look(*seen, tried=(one["id"], False))
        assert bench.fate == fate and bench.missing == ([one["id"]] if fate == "gone" else []), seen


def test_when_the_fingers_cannot_tell():
    for seen, fate in (([], "gone"), ([thing_at(0.27, 0.25)], "left"), ([thing_at(0.36, 0.25, size=0.4)], "gone")):          # 推开了的，样子不会变；样子不一样的是别的东西
        bench = Bench()
        (one,) = bench.look(thing_at(0.20, 0.20))
        bench.brain.scene.views_board["cam_high"].rgb_bgr[:, 320:] = 200
        bench.look(*seen, tried=(one["id"], None))
        assert bench.fate == fate and not bench.missing


def test_landed_on_top_of_another():
    bench = Bench()
    one, two = bench.look(thing_at(0.16, 0.20), thing_at(0.30, 0.20, size=0.3))
    (now,) = bench.look(thing_at(0.30, 0.20), tried=(one["id"], False))         # 大的滑下来，压在小的上面
    assert now["id"] == one["id"] and bench.fate == "left" and not bench.missing
    (now,) = bench.look(thing_at(0.31, 0.20, size=0.3), tried=(one["id"], True))         # 大的拿走了，小的露出来，还是原来的编号
    assert now["id"] == two["id"] and bench.fate == "gone" and not bench.missing


def strip(x: float, y: float) -> DetectedObject:
    """木板边框、影子那样的一长条，只有 3 毫米高。"""
    pts = RNG.uniform([-0.073, -0.0085, 0.0], [0.073, 0.0085, 0.003], (800, 3)) + [x, y, 0.0]
    mask = np.zeros((480, 640), bool)
    u, v = int(x * 1000), int(y * 1000)
    mask[v - 9 : v + 9, u - 73 : u + 73] = True
    return DetectedObject(0, "", 1.0, pts, mask, (u - 73, v - 9, u + 73, v + 9), np.eye(4))


def test_a_flat_strip_is_not_the_thing_that_got_away():
    """2026-12-24 22:48 真机上认错过：选的金属筒没夹住，把木板边框的一条影子当成了它，就不再重试了。"""
    bench = Bench()
    (one,) = bench.look(thing_at(0.20, 0.20))
    bench.look(strip(0.22, 0.22), tried=(one["id"], False))
    assert bench.fate == "gone" and one["id"] in bench.missing
    now = {o["mm"][2] > 10: o["id"] for o in bench.look(strip(0.22, 0.22), thing_at(0.26, 0.24))}          # 再看一眼又认出来了：还是它
    assert now[True] == one["id"]


def test_rolled_against_another_and_seen_as_one():
    bench = Bench()
    one, two = bench.look(thing_at(0.20, 0.20, size=0.5), thing_at(0.26, 0.20))
    (whole,) = bench.look(thing_at(0.24, 0.20, size=1.6), tried=(one["id"], False))
    assert bench.fate == "left" and one["id"] in [whole["id"], *whole["also"]] and two["id"] in [whole["id"], *whole["also"]]

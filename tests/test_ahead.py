"""离线验证：没挪过的物体沿用算好的抓法，旁边有变化的才重算；避障点云换目标时只重算一小块，结果和从头算一样；上面压着东西的认得出来。"""

import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real import brain as B  # noqa: E402
from anygrasp_real import perception as P  # noqa: E402
from anygrasp_real.collision import one_per_cell  # noqa: E402
from anygrasp_real.config import apply, load_bench_config  # noqa: E402
from anygrasp_real.planner import buried  # noqa: E402

RNG = np.random.default_rng(3)
CFG = load_bench_config()
PX = 900.0          # 画面上 1 米多少像素


def block(x: float, y: float, z: float = 0.0, size=(0.05, 0.04, 0.04)) -> P.DetectedObject:
    """木板坐标系里的一个盒子，只看得见顶面和侧面。"""
    p = RNG.uniform(-0.5, 0.5, (2500, 3))
    k = RNG.integers(0, 5, len(p))
    for axis, side, n in ((2, 0.5, 0), (0, 0.5, 1), (0, -0.5, 2), (1, 0.5, 3), (1, -0.5, 4)):
        p[k == n, axis] = side
    p = p * size + [x, y, z + size[2] / 2.0]
    mask = np.zeros((480, 640), bool)
    u, v, a, b = int(320 - (y - 0.0) * PX), int(440 - x * PX), int(size[1] / 2 * PX), int(size[0] / 2 * PX)
    mask[v - b : v + b, u - a : u + a] = True
    return P.DetectedObject(0, "", 1.0, p, mask, (u - a, v - b, u + a, v + b), CFG.T_left_board)


def thinker(monkeypatch, worth: dict[int, float]) -> tuple[B.Brain, list[int]]:
    """只有"该算谁"的那一半。worth: 哪个物体有多大把握；返回的列表里记着真的算了谁。"""
    b, asked = B.Brain.__new__(B.Brain), []
    b.cfg, b.kin, b.things, b._ahead, b._crew = CFG, None, [], [], ThreadPoolExecutor(1)

    def work(cfg, kin, scene, obj):
        n = next(t.id for t in b.things if t.obj is obj)
        asked.append(n)
        return SimpleNamespace(candidates=[SimpleNamespace(worth=worth.get(n, 0.5))], reason="")

    monkeypatch.setattr(B, "_work", work)
    return b, asked


def ask(b: B.Brain, gone: tuple[int, ...] = ()) -> None:
    there = [t for t in b.things if t.id not in gone]
    for job in b._ask(Future(), there, there).values():
        job.result()


def test_only_what_changed_is_worked_out_again(monkeypatch):
    b, asked = thinker(monkeypatch, {1: 0.95, 2: 0.6})
    b.things = [B.Thing(i, block(x, y), np.zeros(3)) for i, (x, y) in enumerate(((0.25, 0.00), (0.32, 0.00), (0.25, 0.07), (0.40, -0.09)), 1)]
    ask(b)
    assert sorted(asked) == [1, 2, 3, 4]
    ask(b)
    assert len(asked) == 4                                  # 什么都没变：全用算好的
    ask(b, gone=(4,))
    assert len(asked) == 4                                  # 远处的拿走了：也不用重算
    ask(b, gone=(3, 4))
    assert asked[4:] == [2]                                 # 1 旁边少了东西，可它本来就很有把握；2 没把握，重算
    b.things[0].stamp, b.things[0].known = B._new_stamp(), {}
    del asked[:]
    ask(b)
    assert 1 in asked and 4 not in asked and set(asked) <= {1, 2, 3}          # 1 挪了：它和挨着它的重算，远的不用


def test_a_neighbour_leaving_only_matters_when_unsure(monkeypatch):
    b, asked = thinker(monkeypatch, {1: 0.95, 2: 0.6})
    b.things = [B.Thing(1, block(0.25, 0.00), np.zeros(3)), B.Thing(2, block(0.25, 0.10), np.zeros(3)), B.Thing(3, block(0.25, 0.05), np.zeros(3))]
    ask(b)
    del asked[:]
    ask(b, gone=(3,))
    assert asked == [2]


def test_jobs_that_did_not_start_are_dropped(monkeypatch):
    b, asked = thinker(monkeypatch, {})
    b.things = [B.Thing(i, block(0.2 + 0.06 * i, 0.0), np.zeros(3)) for i in range(1, 4)]
    hold = Future()
    b._crew.submit(hold.result)                              # 唯一的线程先占着
    jobs = b._ask(Future(), b.things, b.things)
    b._drop_jobs()
    hold.set_result(None)
    b._crew.shutdown()
    assert all(j.cancelled() for j in jobs.values()) and not asked and not any(t.known for t in b.things)


def test_not_moved_keeps_the_stamp(monkeypatch):
    b, _ = thinker(monkeypatch, {})
    view = SimpleNamespace(rgb_bgr=np.full((480, 640, 3), 90, np.uint8))
    b.scene, b.unseen, b._ids = SimpleNamespace(views_board={"cam_high": view}, robot_mask_high=np.zeros((480, 640), bool)), [], 0
    b._who_is_who([block(0.25, 0.0), block(0.36, 0.05)], None)
    for t in b.things:
        t.known[frozenset()] = Future()
    was = [t.stamp for t in b.things]
    look = lambda mask, others: SimpleNamespace(same=True, seen=1.0, shift_px=np.zeros(2) if mask[215, 320] else np.array([4.0, 0.0]))        # noqa: E731
    b._who_is_who([block(0.25, 0.0), block(0.36, 0.05)], None, now=SimpleNamespace(look=look))
    assert [t.stamp == s for t, s in zip(b.things, was)] == [True, False] and [bool(t.known) for t in b.things] == [True, False]
    b._who_is_who([block(0.25, 0.0), block(0.36, 0.05)], None)
    assert not any(t.known for t in b.things)                # 没法和上一张比：都重算


def test_obstacles_around_another_target_are_the_same_as_from_scratch():
    things = [block(0.25, 0.00), block(0.25, 0.045), block(0.36, -0.06, size=(0.08, 0.05, 0.09))]
    flying = RNG.uniform([0.15, -0.1, 0.02], [0.43, 0.1, 0.2], (60, 3))          # 飘在空中的噪点
    table = np.column_stack([RNG.uniform(0.0, 0.6, 4000), RNG.uniform(-0.4, 0.2, 4000), np.full(4000, -0.042)])
    pts = np.vstack([*(o.points for o in things), flying, table])
    pts = apply(CFG.T_left_board, pts[RNG.permutation(len(pts))])
    solid = P.Solid(CFG, {}, pts)
    for obj in (*things, None):
        on_board = apply(CFG.T_board_left, pts)
        keep = on_board[:, 2] > 0.012 - float(CFG.safety["table_below_board_m"])
        keep &= ~(P.in_board(on_board, CFG, 0.02) & (on_board[:, 2] <= 0.007))
        if obj is not None:
            keep &= ~P._belongs({}, on_board, obj, things)
        want = pts[keep]
        want = P._drop_isolated(want[one_per_cell(want, 0.006)], 0.015, 4)
        got = solid.but(obj, things)
        assert np.array_equal(got, want) and (obj is None or len(got) < len(solid.but(None, things)))


def test_something_on_top_is_noticed():
    low, on_top, beside = block(0.28, 0.0, size=(0.08, 0.08, 0.03)), block(0.28, 0.0, z=0.03), block(0.28, 0.066, size=(0.08, 0.04, 0.12))
    left = lambda o: apply(CFG.T_left_board, o.points)        # noqa: E731
    assert buried(CFG, left(on_top), left(low))
    assert not buried(CFG, left(beside), left(low))
    assert not buried(CFG, left(low), left(on_top))
    assert not buried(CFG, np.zeros((0, 3)), left(low))

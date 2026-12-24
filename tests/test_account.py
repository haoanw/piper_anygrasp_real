"""离线验证：记账。每抓一次的经过都是编好的，只看最后数出来放进竹篮几个、不见了几个对不对。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real.brain import Glance, Next, Stage  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.pipeline import Got, PickPipeline  # noqa: E402

CFG = load_bench_config()
OK, HIDDEN = Glance(True, True), Glance(False, True, "手臂挡住了下一个物体")
HELD, SLIPPED = Got(True, "", 0.04, True, glance=OK), Got(False, "搬运途中掉了", 0.04, True)
DOUBT = Got(True, "", 0.003, True, sure=False)


def stage(*ids: int, fate: str = "", back=(), missing=(), also=None, part_of=None) -> Stage:
    """also: {现在的编号: [原来被看成好几块时的编号]}。part_of: {新编号: 原来和它看成一个的}。"""
    objects = [{"id": i, "name": f"物体{i}", "state": "free", "why": "", "note": "", "part_of": (part_of or {}).get(i), "also": (also or {}).get(i, [])} for i in ids]
    return Stage(1, objects, {"seconds": 0.0}, fate, list(back), 0.0, None, list(missing))


def run(steps: list, stages: list[Stage], picks: list[int] | None = None):
    """steps: 依次抓 (编号, 经过, 一起抓的另外几个)。stages: 依次认出来的木板。"""
    steps, stages, said, numbers = list(steps), list(stages), [], {}

    def ask(what, *a):
        if what == "missed":
            return 1
        return upcoming() if what == "next" else None

    def upcoming() -> Next:
        if not steps:
            return Next(None, "", None, {}, {}, "", {})
        return Next(steps[0][0], "", SimpleNamespace(), {}, {}, "", {}, list(steps[0][2]))

    def pick(arm, nxt, *a) -> Got:
        got = steps.pop(0)[1]
        return Got(got.carried, got.note, got.touched_m, got.at_basket, got.sure, got.glance, upcoming() if got.glance is not None and got.glance.ok else None)

    pipe = PickPipeline(CFG, snap=None, mind=SimpleNamespace(ask=ask), read_pose=None, new_run_dir=lambda: None, log=said.append)
    pipe._wait, pipe._pick, pipe.see = lambda x, arm=None: x, pick, lambda arm, **k: stages.pop(0)
    pipe._to_look = pipe._note = lambda *a: None
    pipe._unchanged = lambda *a: False
    pipe.publish = lambda **k: numbers.update(k)
    clock = iter(np.arange(1000.0))
    res = pipe._run(SimpleNamespace(now=lambda: next(clock), target=lambda: np.zeros(6)), picks, "", False, 20, False, None)
    assert numbers["placed"] == res.placed and numbers["lost"] == res.lost and not steps and not stages
    return res.placed, res.lost, [*said, res.message]


def test_one_after_the_other():
    placed, lost, said = run([(1, HELD, ()), (2, HELD, ())], [stage(1, 2), stage()], [1, 2])
    assert (placed, lost, said[-1]) == (2, 0, "选的都抓完了")


def test_nearly_closed_fingers_do_not_count_until_seen_again():
    placed, lost, said = run([(1, DOUBT, ()), (1, HELD, ())], [stage(1), stage(1, fate="left"), stage()], [1])         # 其实只是推开了
    assert (placed, lost) == (1, 0) and any("还在木板上" in m for m in said)
    assert run([(1, DOUBT, ())], [stage(1), stage(fate="gone")], [1])[:2] == (1, 0)                                    # 是薄片，真的拿走了


def test_slipped_on_the_way():
    placed, lost, said = run([(1, SLIPPED, ()), (2, HELD, ())], [stage(1, 2), stage(2, fate="gone", missing=[1]), stage(missing=[1])], [1, 2])
    assert (placed, lost) == (1, 1) and "有 1 个找不到了" in said[-1]
    assert run([(1, SLIPPED, ()), (1, HELD, ())], [stage(1), stage(1, fate="left"), stage()], [1])[:2] == (1, 0)
    assert run([(1, SLIPPED, ())], [stage(1), stage(8, 9, fate="new")], [1])[:2] == (0, 0)


def test_believed_gone_but_still_there():
    got = Got(True, "", 0.04, True, glance=HIDDEN)
    assert run([(1, got, ()), (1, HELD, ())], [stage(1), stage(1, back=[1]), stage()], [1])[:2] == (1, 0)


def test_neighbours_that_went_along():
    placed, lost, said = run([(1, HELD, (2,))], [stage(1, 2, 3), stage(3, missing=[2])], [1, 2])              # 挨在一起的两个，一次拿走
    assert (placed, lost, said[-1]) == (2, 0, "选的都抓完了")
    placed, lost, said = run([(1, HELD, ())], [stage(1, 2), stage(missing=[2])], [1, 2])                      # 没打算抓的那个也不见了
    assert (placed, lost) == (1, 1) and any("没抓就不见了" in m for m in said)
    assert run([(1, HELD, ())], [stage(1, 2), stage(missing=[2])], [1])[:2] == (1, 0)                         # 没选它，不算在这一轮里


def test_numbers_that_changed_are_followed():
    whole = stage(1, 2, fate="left", also={2: [3]})                                   # 2 和 3 其实是一个，现在叫 2；选的是 3
    assert run([(1, SLIPPED, ()), (1, HELD, ())], [stage(1, 2, 3), whole, stage(missing=[2])], [1, 3])[:2] == (1, 1)
    split = stage(1, 4, fate="left", part_of={4: 1})                                  # 1 其实是两个，分出来的叫 4
    assert run([(1, SLIPPED, ()), (1, HELD, ())], [stage(1), split, stage(missing=[4])], [1])[:2] == (1, 1)

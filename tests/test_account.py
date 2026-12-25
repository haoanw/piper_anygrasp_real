"""离线验证：记账。每抓一次的经过都是编好的，只看最后数出来放进竹篮几个、不见了几个对不对。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real import brain  # noqa: E402
from anygrasp_real.brain import Brain, Glance, Next, Stage  # noqa: E402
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


def run(steps: list, stages: list[Stage], picks: list[int] | None = None, hides: float = 1.0, turns: list | None = None, only_one: bool = False):
    """steps: 依次抓 (编号, 经过, 一起抓的另外几个)；None 是没有能抓的了、但有试够了先跳过的。stages: 依次认出来的木板。

    hides: 停在竹篮上方时手臂挡住木板的多少。turns: 记下每次认之前转没转开。
    """
    steps, stages, said, numbers, turns = list(steps), list(stages), [], {}, turns if turns is not None else []

    def ask(what, *a):
        if what == "missed":
            return 1
        return upcoming() if what == "next" else None

    def upcoming() -> Next:
        if not steps or steps[0] is None:
            return Next(None, "", None, {}, {9: "试了 3 次没抓起来"} if steps and steps.pop(0) is None else {}, "", {})
        return Next(steps[0][0], "", SimpleNamespace(hides=hides, drop=None, above_basket=None), {}, {}, "", {}, list(steps[0][2]))

    def pick(arm, nxt, *a) -> Got:
        got = steps.pop(0)[1]
        return Got(got.carried, got.note, got.touched_m, got.at_basket, got.sure, got.glance, upcoming() if got.glance is not None and got.glance.ok else None)

    pipe = PickPipeline(CFG, snap=None, mind=SimpleNamespace(ask=ask), read_pose=None, new_run_dir=lambda: None, log=said.append)
    pipe._wait, pipe._pick, pipe._note = lambda x, arm=None: x, pick, lambda *a: None
    pipe.see = lambda arm, at_basket=False, **k: (turns.append("原地" if at_basket else "转开"), stages.pop(0))[1]
    pipe._to_look = lambda *a: None
    pipe._unchanged = lambda *a: False
    pipe.publish = lambda **k: numbers.update(k)
    clock = iter(np.arange(1000.0))
    res = pipe._run(SimpleNamespace(now=lambda: next(clock), target=lambda: np.zeros(6)), picks, "", False, 20, only_one, None)
    assert numbers["placed"] == res.placed and numbers["lost"] == res.lost and not steps and not stages
    return res.placed, res.lost, [*said, res.message]


def test_one_after_the_other():
    placed, lost, said = run([(1, HELD, ()), (2, HELD, ())], [stage(1, 2), stage()], [1, 2])
    assert (placed, lost, said[-1]) == (2, 0, "选的都抓完了")


def test_nearly_closed_fingers_do_not_count_until_seen_again():
    placed, lost, said = run([(1, DOUBT, ()), (1, HELD, ())], [stage(1), stage(1, fate="left"), stage()], [1])         # 其实只是推开了
    assert (placed, lost) == (1, 0) and any("还在木板上" in m for m in said)
    assert run([(1, DOUBT, ())], [stage(1), stage(fate="gone")], [1])[:2] == (1, 0)                                    # 是薄片，真的拿走了
    unclear = Got(True, "", 0.006, True, sure=False, glance=Glance(False, False, "有物体被碰动了"))                    # 软玩具夹扁了，照片也没看清
    placed, lost, said = run([(1, unclear, ()), (1, HELD, ())], [stage(1), stage(1, fate="left"), stage()], [1])
    assert (placed, lost) == (1, 0) and sum("有物体被碰动了" in m for m in said) == 1
    assert run([(1, unclear, ())], [stage(1), stage(fate="gone")], [1])[:2] == (1, 0)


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
    placed, lost, said = run([(1, HELD, ())], [stage(1, 2), stage(missing=[2])], [1])                         # 没选它，可是碰掉了：也得说
    assert (placed, lost, said[-1]) == (1, 0, "选的都抓完了") and sum("没选的 1 个也不见了" in m for m in said) == 1
    slipped = [(1, SLIPPED, ()), (1, HELD, ())], [stage(1, 2), stage(1, fate="left", missing=[2]), stage(missing=[2])]
    assert run(*slipped, only_one=True)[:2] == (1, 1)                                                         # 只抓一个时，旁边的不见了不算抓完
    placed, lost, said = run([(1, SLIPPED, ())], [stage(1, 2), stage(2, fate="gone", missing=[1])], only_one=True)
    assert (placed, lost) == (0, 1) and "也没确认放进竹篮" in said[-1]


def test_numbers_that_changed_are_followed():
    whole = stage(1, 2, fate="left", also={2: [3]})                                   # 2 和 3 其实是一个，现在叫 2；选的是 3
    assert run([(1, SLIPPED, ()), (1, HELD, ())], [stage(1, 2, 3), whole, stage(missing=[2])], [1, 3])[:2] == (1, 1)
    split = stage(1, 4, fate="left", part_of={4: 1})                                  # 1 其实是两个，分出来的叫 4
    assert run([(1, SLIPPED, ()), (1, HELD, ())], [stage(1), split, stage(missing=[4])], [1])[:2] == (1, 1)


def test_looks_again_right_there_and_turns_aside_only_at_the_end():
    got, turns = Got(True, "", 0.04, True, glance=HIDDEN), []
    placed, lost, said = run([(1, got, ()), (2, got, ()), (3, HELD, ())], [stage(1, 2, 3), stage(2, 3), stage(3), stage(), stage()], [1, 2, 3], hides=0.2, turns=turns)
    assert (placed, lost, said[-1]) == (3, 0, "选的都抓完了") and turns == ["转开", "原地", "原地", "原地", "转开"]


def test_arm_in_the_way_turns_aside():
    turns = []
    run([(1, Got(True, "", 0.04, True, glance=HIDDEN), ()), (2, HELD, ())], [stage(1, 2), stage(2), stage()], [1, 2], hides=0.6, turns=turns)
    assert turns == ["转开"] * 3
    turns.clear()                                                       # 抬起时就掉了，手还在木板上方
    run([(1, Got(False, "抬起时滑掉了", 0.04), ()), (1, HELD, ())], [stage(1), stage(1, fate="left"), stage(), stage()], [1], hides=0.2, turns=turns)
    assert turns == ["转开", "转开", "原地", "转开"]


def test_skipped_ones_get_another_round_when_something_was_taken_away():
    placed, lost, said = run([(1, HELD, ()), None, None, (2, HELD, ())], [stage(1, 2), stage(2), stage()], [1, 2])          # 搬的时候算过一次、认完又算一次，都说没有能抓的
    assert (placed, lost, said[-1]) == (2, 0, "选的都抓完了") and any("再试一轮" in m for m in said)


def test_the_photo_must_be_clear_when_the_fingers_cannot_tell(monkeypatch):
    monkeypatch.setattr(brain, "check_light", lambda view: None)
    more, still = Glance(False, True, "木板上多出了东西"), Glance(False, False, "原来的地方还有东西")

    def look(found: Glance, firm: bool, seen: bool = True, height: float = 0.05) -> tuple[bool, bool, bool]:
        b = Brain.__new__(Brain)
        t = SimpleNamespace(id=1, gone=False, sure=seen, obj=SimpleNamespace(height_m=height))
        b.pretend, b.things, b.scene, b._ahead, b._taken, b._compare, b._after = False, [t], "before", [], 0, lambda *a: found, lambda scene, t: SimpleNamespace(result=lambda: "after")
        got = b.glance(None, None, 0.05, 1, None, firm)
        assert (t.gone, b.scene, b._taken) == ((True, "after", 1) if got.gone else (False, "before", 0))              # 说拿走了才改记录
        return got.ok, got.gone, bool(got.why)

    assert look(OK, True) == look(OK, False) == (True, True, False)
    assert look(OK, True, seen=False) == (True, True, False) and look(OK, False, seen=False) == (False, False, True)  # 手臂挡住了原来的地方：读数清楚才信
    assert look(OK, True, height=0.004) == (True, True, False) and look(OK, False, height=0.004) == (False, False, True)
    assert look(more, True) == (False, True, True) and look(more, False) == (False, False, True)                      # 多出来的可能就是它
    assert look(still, True) == look(still, False) == (False, False, True)

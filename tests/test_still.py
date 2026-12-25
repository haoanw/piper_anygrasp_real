"""离线验证：伸下去之前再比一次。东西被拿走、挪开了就不伸下去，挪了一点就跟着挪，人手还在就停着等；手指、线缆挡在前面不能误报。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real.brain import Stage  # noqa: E402
from anygrasp_real.cameras import CameraView  # noqa: E402
from anygrasp_real.changes import WIDE_PX, Before, arm_pixels, slid  # noqa: E402
from anygrasp_real.config import apply, load_bench_config  # noqa: E402
from anygrasp_real.mind import Ready  # noqa: E402
from anygrasp_real.motion import rounded, timed  # noqa: E402
from anygrasp_real.pipeline import COVERED, DOUBTS, Glimpse, PickPipeline  # noqa: E402
from anygrasp_real.segment import BoardFit, polygon_mask, roi_polygon  # noqa: E402

CFG = load_bench_config()
FLAT, H, W = BoardFit(0.0, 0.0, 0.0, 0, 0.0), 480, 640
LOOKS = np.random.default_rng(5).uniform(60, 200, (24, 24))
OVER_BOARD = np.radians([10.29, 102.14, -79.16, -0.01, 59.09, -4.82])


def photo(*things, frame="board"):
    """木板上放几样东西拍一张。things: (左上角 u、v, 宽、高 像素, 离板面多高 米, 有没有花纹)。"""
    T = CFG.T_board_left @ CFG.T_left_from_cam("cam_high")
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - 325.0) / 605.0, (v - 253.0) / 605.0, np.ones((H, W))], -1) @ T[:3, :3].T
    grain = 170 + 8 * np.sin(u / 9.0) + np.random.default_rng(1).normal(0, 2, (H, W))
    high, gray = np.zeros((H, W)), grain.copy()
    for x, y, w, h, up, marked in things:
        high[y : y + h, x : x + w] = up
        iv, iu = np.mgrid[0:h, 0:w]
        gray[y : y + h, x : x + w] = LOOKS[iv * 24 // h, iu * 24 // w] if marked else 40.0
    depth = ((high - T[2, 3]) / rays[..., 2]).astype(np.float32)
    rgb = np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[..., None], 3, 2)
    return CameraView("cam_high", "cam_high", rgb, depth, 605.0, 605.0, 325.0, 253.0, T if frame == "board" else CFG.T_left_board @ T)


def middle():
    """木板中间在画面上哪里。"""
    return np.round(photo().project(np.array([[0.30, 0.0, 0.0]]))[0]).astype(int)


CU, CV = middle()
BOX = (CU - 24, CV - 18, 48, 36, 0.03, True)
NOBODY = np.zeros((H, W), bool)
MASK = NOBODY.copy()
MASK[CV - 18 : CV + 18, CU - 24 : CU + 24] = True


def where(*things, arm=NOBODY, before=BOX, height=0.03):
    return Before(photo(before), FLAT, NOBODY).after(photo(*things), arm).where(MASK, NOBODY, height)


def test_untouched_gone_and_moved():
    assert where(BOX)[0] == "here"
    assert where()[0] == "gone" and where((CU + 60, CV + 40, 48, 36, 0.03, True))[0] == "gone"
    word, px = where((BOX[0] + 6, BOX[1] - 3, *BOX[2:]))
    assert word == "moved" and np.allclose(px, [6, -3], atol=0.6)
    view = photo(BOX)
    assert 0.005 < np.linalg.norm(slid(view, MASK, 0.03, px)) < 0.012             # 画面上 7 个像素，大约 8 毫米


def test_a_finger_in_front_is_not_a_missing_thing():
    finger = (CU - 24, CV - 18, 40, 36, 0.09, False)                                # 没算进手臂轮廓里的手指挡住了大半，但那里没有变矮
    sheet = (*BOX[:4], 0.004, True)
    assert where(BOX, finger)[0] != "gone" and where(sheet, finger, before=sheet, height=0.004)[0] != "gone"
    arm = NOBODY.copy()
    arm[:, CU - 30 : CU + 21] = True                                                # 手臂几乎全挡住了：看不出来
    assert where(arm=arm)[0] == "hidden"


def test_a_small_thing_that_sticks_out_from_behind_the_arm():
    small, mask = (CU - 12, CV - 12, 24, 24, 0.03, True), NOBODY.copy()
    mask[CV - 12 : CV + 12, CU - 12 : CU + 12] = True
    for cut in (0, 4, 8, 12):
        arm = NOBODY.copy()
        arm[:, : CU - 12 + cut] = True
        look = lambda *t: Before(photo(small), FLAT, NOBODY).after(photo(*t), arm).where(mask, NOBODY, 0.03)[0]        # noqa: B023, E731
        assert (look(small), look()) == ("here", "gone")


def test_flat_things_are_judged_by_their_pattern():
    sheet = (*BOX[:4], 0.004, True)
    assert where(sheet, before=sheet, height=0.004)[0] == "here" and where(before=sheet, height=0.004)[0] == "gone"


def test_a_forearm_counts_and_the_cable_does_not():
    view = photo(BOX)
    board = polygon_mask((H, W), roi_polygon(view, CFG, 0.0), roi_polygon(view, CFG, 0.10))
    reach = lambda *t: Before(view, FLAT, NOBODY).after(photo(BOX, *t), NOBODY).reached_into(board, WIDE_PX)        # noqa: E731
    cable, forearm = (CU + 40, 0, 11, H, 0.10, False), (CU + 40, CV, 55, H - CV, 0.08, False)
    assert not reach() and not reach(cable) and reach(forearm) and reach(cable, forearm)


class Eyes:
    """一直停在物体上方的手臂，加上一张张照片。"""

    def __init__(self, *photos) -> None:
        self.photos, self.t, self.said = list(photos), 0.0, []
        self.pipe = p = PickPipeline(CFG, snap=self.snap, mind=None, read_pose=None, new_run_dir=None, log=self.said.append, save_photos=False)
        p._wait = lambda later, arm=None: later
        p.gripper_view = SimpleNamespace(look=lambda *a: None)
        p.checker.all_arm_cloud = lambda q, w: np.array([[0.0, 0.0, 5.0]])            # 只看物体，手臂不挡
        p._stage = Stage(1, [], {}, before=Before(photo(BOX), FLAT, NOBODY), taken_up=MASK)

    def snap(self, frames):
        return {"cam_high": self.photos.pop(0) if len(self.photos) > 1 else self.photos[0]}

    def read(self):
        return OVER_BOARD.copy(), 0.06

    def now(self):
        return self.t

    def rest(self, seconds):
        self.t += seconds

    def aim(self, glimpse=None, veiled=False):
        lower = self.pipe.kin.fk_link6(OVER_BOARD)
        lower[:3, 3] -= 0.05 * CFG.T_left_board[:3, 2]
        plan = SimpleNamespace(approach_path=[OVER_BOARD, self.pipe.kin.nudge(OVER_BOARD, lower)], lift_path=[OVER_BOARD], obj=SimpleNamespace(mask_high=MASK, height_m=0.03))
        got = self.pipe._aim(self, plan, np.zeros(3), Path("/nonexistent"), glimpse, veiled)
        return None if got is None else self.pipe._tip(got[0][-1]) - self.pipe._tip(plan.approach_path[-1])


def test_does_not_go_down_where_nothing_is():
    e = Eyes(photo(frame="left"))
    assert [e.aim() is None for _ in range(DOUBTS + 2)] == [True] * DOUBTS + [False, True]      # 连着几次都这么说，就抓一下试试，不会卡死
    e = Eyes(photo(BOX, frame="left"))
    np.testing.assert_allclose(e.aim(), np.zeros(3), atol=1e-9)


def test_goes_after_a_thing_that_was_nudged():
    off = Eyes(photo((BOX[0] + 6, BOX[1] - 3, *BOX[2:]), frame="left")).aim()
    want = CFG.T_left_board[:3, :3] @ slid(photo(BOX), MASK, 0.03, np.array([6.0, -3.0]))
    np.testing.assert_allclose(off, want, atol=0.0012)


def test_waits_for_the_hand():
    hand = [photo(BOX, (CU + 40 + 7 * k, CV + 5 * k, 55, H, 0.08, False), frame="left") for k in range(6)]       # 手在动
    e = Eyes(*hand, photo(BOX, frame="left"))
    assert np.abs(e.aim()).max() < 1e-9 and e.t > 1.0 and any("拿开以后继续" in m for m in e.said)
    e = Eyes(*hand, photo(frame="left"))
    assert e.aim() is None                                                          # 手拿开了，东西也拿走了


def test_a_thing_at_the_edge_of_the_picture_is_not_a_hand():
    e = Eyes(photo(BOX, (CU + 40, CV + 90, 55, H, 0.08, False), frame="left"))          # 一直连到画面边上，但一动不动
    assert e.aim() is None and e.t < 1.0                                            # 不傻等，马上重新认


def test_a_photo_on_the_way_when_the_arm_will_hide_the_thing():
    pipe = PickPipeline(CFG, snap=None, mind=None, read_pose=None, new_run_dir=None, log=lambda m: None, save_photos=False)
    cover = lambda q: arm_pixels(photo(), apply(CFG.T_board_left, pipe.checker.all_arm_cloud(q)))        # noqa: E731
    vs, us = np.nonzero(cover(OVER_BOARD) & ~cover(CFG.left_arm.look))
    u, v = int(np.median(us)), int(np.median(vs))
    mask = NOBODY.copy()
    mask[v - 12 : v + 12, u - 12 : u + 12] = True                                    # 停在上方时，手臂正好挡住它
    assert cover(OVER_BOARD)[mask].mean() > COVERED
    thing, path = (u - 12, v - 12, 24, 24, 0.03, True), rounded([CFG.left_arm.look, OVER_BOARD])
    plan = SimpleNamespace(obj=SimpleNamespace(mask_high=mask, height_m=0.03))
    pipe._stage = Stage(1, [], {}, before=Before(photo(thing), FLAT, NOBODY), taken_up=mask)
    way = timed(path, pipe.speed, pipe.accel)

    def go(shot):
        """手臂沿路走一趟，返回 (什么时候拍的, 看到了什么)。"""
        at, taken = [0.0], []
        pipe.snap = lambda n: (taken.append(at[0]), Ready.of(shot))[1]
        g = Glimpse(pipe, SimpleNamespace(read=lambda: (way.at(at[0]), 0.08)), plan, path)
        g.when.exception()                                                          # 等它算完
        for at[0] in np.arange(0.02, way.seconds, 0.02):
            g(at[0], 0.08, way.seconds - at[0])
        return taken, g.result()[0]

    taken, seen = go(lambda: {"cam_high": photo(thing, frame="left")})
    assert len(taken) == 1 and seen == "here"
    assert cover(way.at(taken[0]))[mask].mean() <= COVERED < cover(way.at(taken[0] + 0.45))[mask].mean()      # 快要挡住之前才拍
    assert go(lambda: {"cam_high": photo(frame="left")}) == (taken, "gone")
    assert go(lambda: 1 / 0)[1] == "hidden"                                        # 相机没出图：当没看见
    there, back = path, rounded([OVER_BOARD, CFG.left_arm.look, OVER_BOARD])        # 出发时也挡着，路上让开了一会儿：趁那时候拍
    path, way = back, timed(back, pipe.speed, pipe.accel)
    late, seen = go(lambda: {"cam_high": photo(thing, frame="left")})
    assert len(late) == 1 and seen == "here" and cover(way.at(0.0))[mask].mean() > COVERED >= cover(way.at(late[0]))[mask].mean()
    path, way = there, timed(there, pipe.speed, pipe.accel)
    pipe._before_covered = lambda *a: 1 / 0
    assert go(None) == ([], "hidden")


def test_the_earlier_look_decides_when_the_arm_is_in_the_way():
    gone, here = SimpleNamespace(result=lambda: ("gone", np.zeros(3))), SimpleNamespace(result=lambda: ("here", np.zeros(3)))
    e = Eyes(photo(BOX, frame="left"))
    assert e.aim(gone) is not None                                                  # 停稳了看得见，就听后来这张的
    e.pipe._seen_standing = lambda *a: ("hidden", np.zeros(3))
    assert e.aim(gone) is None and e.aim(here) is not None and e.aim() is not None
    blind = SimpleNamespace(result=lambda: ("hidden", np.zeros(3)))
    assert e.aim(blind) is not None and e.aim(blind, veiled=True) is None and e.aim(here, veiled=True) is not None      # 它可能被碰动了：没看见就不伸下去

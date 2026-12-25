"""离线验证：松手时看一眼。拿走上面那个露出下面的，也算抓走了；没有深度的地方看图案；不碍着下一个的变化不用停下来重认。"""

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real import brain as B  # noqa: E402
from anygrasp_real import perception as P  # noqa: E402
from anygrasp_real.cameras import CameraView  # noqa: E402
from anygrasp_real.changes import Before  # noqa: E402
from anygrasp_real.collision import CollisionChecker  # noqa: E402
from anygrasp_real.config import apply, load_bench_config  # noqa: E402
from anygrasp_real.kinematics import PiperKinematics  # noqa: E402
from anygrasp_real import segment as S  # noqa: E402
from anygrasp_real.segment import BoardFit  # noqa: E402

CFG = load_bench_config()
FLAT, H, W = BoardFit(0.0, 0.0, 0.0, 0, 0.0), 480, 640
T = CFG.T_board_left @ CFG.T_left_from_cam("cam_high")
RAYS = np.stack([(np.mgrid[0:H, 0:W][1] - 325.0) / 605.0, (np.mgrid[0:H, 0:W][0] - 253.0) / 605.0, np.ones((H, W))], -1) @ T[:3, :3].T
NOBODY = np.zeros((H, W), bool)


def photo(*things, blind=None):
    """things: (左上角 u、v, 宽、高 像素, 底和顶离板面多高 米, 第几种花纹)。blind: 这些像素没有深度。"""
    v, u = np.mgrid[0:H, 0:W]
    gray, high = 170 + 8 * np.sin(u / 9.0) + np.random.default_rng(1).normal(0, 2, (H, W)), np.zeros((H, W))
    for x, y, w, h, _, up, kind in things:
        iv, iu = np.mgrid[0:h, 0:w]
        gray[y : y + h, x : x + w], high[y : y + h, x : x + w] = np.random.default_rng(kind).uniform(40, 220, (12, 12))[iv * 12 // h, iu * 12 // w], up
    depth = ((high - T[2, 3]) / RAYS[..., 2]).astype(np.float32)
    if blind is not None:
        depth[blind] = np.nan
    return CameraView("cam_high", "cam_high", np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[..., None], 3, 2), depth, 605.0, 605.0, 325.0, 253.0, CFG.T_left_board @ T)


CU, CV = np.round(photo().project(apply(CFG.T_left_board, np.array([[0.30, 0.0, 0.0]])))[0]).astype(int)
TOP, UNDER, NEXT, FAR = (CU - 24, CV - 18, 48, 36, 0.03, 0.06, 1), (CU - 24, CV - 18, 48, 36, 0.0, 0.03, 2), (CU + 50, CV - 15, 30, 30, 0.0, 0.03, 3), (CU - 90, CV - 15, 30, 30, 0.0, 0.03, 4)


def place(x: tuple) -> np.ndarray:
    m = NOBODY.copy()
    m[x[1] : x[1] + x[3], x[0] : x[0] + x[2]] = True
    return m


def thing(number: int, x: tuple) -> B.Thing:
    m = place(x)
    ys, xs = np.nonzero(m)
    p = T[:3, 3] + RAYS[ys, xs] * ((np.linspace(x[4], x[5], len(ys)) - T[2, 3]) / RAYS[ys, xs, 2])[:, None]
    return B.Thing(number, P.DetectedObject(number, "", 1.0, p, m, (x[0], x[1], x[0] + x[2], x[1] + x[3]), CFG.T_left_board), np.zeros(3))


def glance(before: list, after: list, blind=None, free=True, arm=NOBODY, ahead=True):
    """抓走了 before 里的第一个，下一个是第二个。free: 冒出来的东西碍不碍着它。返回 (看出来的, 那些冒出来的点, 记着的物体)。"""
    b, asked = B.Brain.__new__(B.Brain), []
    b.cfg, b.pretend, b.things = CFG, False, [thing(i, x) for i, x in enumerate(before, 1)]
    now = photo(*before)
    b.before, b._tall, b._still = Before(dataclasses.replace(now, T_left_cam=T), FLAT, NOBODY), None, 0
    b._coming = (SimpleNamespace(), 2) if ahead else None
    b.planner = SimpleNamespace(still_free=lambda plan, points: (asked.append(points), free)[1])
    b._hidden_from = lambda q, w: arm
    return b._compare(photo(*after, blind=blind), None, 0.05, 1, None if ahead else 2), asked, b.things


def test_nothing_else_changed():
    look, asked, _ = glance([TOP, NEXT, FAR], [NEXT, FAR])
    assert look.ok and look.gone and not look.why and not asked
    look = glance([TOP, NEXT, FAR], [TOP, NEXT, FAR])[0]
    assert not look.ok and not look.gone


def test_the_one_underneath_comes_to_light():
    look, asked, _ = glance([TOP, NEXT, FAR], [UNDER, NEXT, FAR])
    assert look.ok and look.gone and look.why == "下面还有东西"
    p = apply(CFG.T_board_left, asked[0])
    assert len(p) > 30 and np.abs(p[:, 2] - 0.03).max() < 0.004                                  # 露出来的那个，要当成障碍物
    assert not glance([TOP, NEXT, FAR], [UNDER, NEXT, FAR], free=False)[0].ok                     # 碍着下一个：重新认
    assert not glance([TOP, NEXT, FAR], [UNDER, NEXT, FAR], ahead=False)[0].ok                    # 下一个还没定好怎么抓：重新认


def test_no_depth_where_it_was():
    look = glance([TOP, NEXT, FAR], [TOP, NEXT, FAR], blind=place(TOP))[0]
    assert not look.ok and not look.gone                                                          # 图案还在：没抓走
    look, asked, things = glance([TOP, NEXT, FAR], [NEXT, FAR], blind=place(TOP))
    assert look.ok and look.gone and look.why
    assert len(asked[0]) >= len(things[0].obj.points_left)                                        # 下面还有没有看不出来：原来的地方先当它占着


def test_a_moved_neighbour_does_not_stop_the_next_one():
    near = (NEXT[0], NEXT[1] + 45, 30, 30, 0.0, 0.03, 6)
    gone_off = (near[0] + 9, near[1] + 7, *near[2:])
    look, _, things = glance([TOP, NEXT, near], [NEXT, gone_off])
    assert look.ok and [t.moved for t in things] == [False, False, True]                          # 挪了的先不抓，等下次认
    assert not glance([TOP, NEXT, near], [NEXT, gone_off], free=False)[0].ok
    look = glance([TOP, NEXT, FAR], [(NEXT[0] + 9, NEXT[1] - 7, *NEXT[2:]), FAR])[0]
    assert not look.ok and look.gone                                                              # 挪的正是下一个


def test_a_hidden_next_one_has_to_be_seen_before_going_down():
    close = (CU + 28, CV - 15, 30, 30, 0.0, 0.03, 3)
    look = glance([TOP, close, FAR], [close, FAR], arm=place(close))[0]
    assert look.ok and look.veiled                                                                # 挨着刚抓的，可能被带着动了：先往那边走，看清楚了再伸下去
    assert not glance([TOP, close, FAR], [close, FAR], arm=place(close), ahead=False)[0].ok
    away = (CU - 15, CV - 95, 30, 30, 0.0, 0.03, 3)
    assert not glance([TOP, away, NEXT], [away, NEXT], arm=place(away))[0].veiled                 # 离得远，碰不到
    assert not glance([TOP, close, FAR], [close, FAR])[0].veiled


def test_small_flickers_of_the_depth_are_nothing_new():
    speck, crumb = (CU, CV + 60, 5, 5, 0.0, 0.02, 5), (CU, CV + 60, 14, 14, 0.0, 0.02, 5)
    look, asked, _ = glance([TOP, NEXT, FAR], [NEXT, FAR, speck])
    assert look.ok and not look.why and not asked
    look, asked, _ = glance([TOP, NEXT, FAR], [NEXT, FAR, crumb], free=False)
    assert not look.ok and look.why == "木板上多出了东西" and len(asked[0]) > 5


def test_share_hidden_counts_only_what_is_left():
    view = dataclasses.replace(photo(), T_left_cam=T)
    check, q = CollisionChecker(CFG, PiperKinematics(CFG.left_arm)), np.radians([[10.29, 102.14, -79.16, -0.01, 59.09, -4.82]])
    arm = B.arm_pixels(view, apply(CFG.T_board_left, check.all_arm_cloud(q[0], 0.05)))
    seen = lambda *m: float(P.BoardSight(CFG, check, view, list(m)).hidden(q, 0.05)[0])           # noqa: E731
    ys, xs = np.nonzero(arm & P.polygon_mask((H, W), P.roi_polygon(view, CFG, 0.0)))
    k = len(ys) // 2
    under, away = place((xs[k] - 10, ys[k] - 10, 20, 20)), place((*np.array(np.nonzero(~arm[:, 40:200].any(0)))[:, 0] + 42, CV, 16, 16)[:4]) if (~arm[:, 40:200].any(0)).any() else NOBODY
    assert seen(under) > 0.8 and (not away.any() or seen(away) < 0.1) and 0.0 < P.BoardSight(CFG, check, view).hidden(q, 0.05)[0] < 1.0


def test_the_arms_own_cable_is_not_a_thing():
    view, none = dataclasses.replace(photo(), T_left_cam=T), np.zeros((H, W), bool)
    corners = P.roi_polygon(view, CFG, 0.0)
    (x0, y0), x1 = corners.min(0).astype(int), int(corners.max(0)[0])
    ys, xs = np.mgrid[0:H, 0:W]
    bow = np.abs(ys - (CV + 30 - 0.002 * (xs - CU) ** 2)) < 5                                      # 从木板左边外面一直横到右边外面
    cable = np.where(bow & (xs > x0 - 60) & (xs < x1 + 60), 0.15, 0.0)
    assert P.hanging_cable(view, CFG, cable, none)[bow & (xs > x0) & (xs < x1)].mean() > 0.95
    on_top = np.where(np.abs(xs - CU) < 45, np.maximum(cable, 0.12 * (np.abs(ys - CV - 30) < 40)), cable)
    assert P.hanging_cable(view, CFG, on_top, none).sum() < bow.sum()                              # 压在高东西上的那一段不算，也不能把东西抹掉
    pen = np.where((np.abs(xs - CU) < 5) & (ys > y0 - 60) & (ys < CV), np.interp(ys, [y0 - 60, CV], [0.20, 0.02]), 0.0)
    assert not P.hanging_cable(view, CFG, pen, none).any()                                         # 竖着的笔，有一头立在木板上
    bridge = np.where((np.abs(ys - CV) < 5) & (np.abs(xs - CU) < 60), 0.08, 0.0)
    assert not P.hanging_cable(view, CFG, bridge, none).any()                                      # 架在两样东西上的笔，两头都在木板上方
    assert not P.hanging_cable(view, CFG, np.zeros((H, W)), none).any()


def test_a_shadow_has_no_edge():
    lab = np.full((H, W, 3), 70.0, np.float32)
    ys, xs = np.mgrid[0:H, 0:W]
    blob = np.hypot(xs - CU, ys - CV)
    soft, hump, mark = lab.copy(), 0.005 * np.exp(-((blob / 14.0) ** 2)), blob < 10
    soft[..., 0] -= 15.0 * np.exp(-((blob / 25.0) ** 2))
    assert not S.has_edge(mark, soft, hump, np.zeros((H, W), bool))
    paper = lab.copy()
    paper[mark, 0] += 12.0
    assert S.has_edge(mark, paper, np.zeros((H, W)), np.zeros((H, W), bool))
    assert S.has_edge(mark, lab, np.where(mark, 0.012, 0.0), np.zeros((H, W), bool))               # 和木板一个颜色，但是有厚度


def test_old_depth_left_behind_is_not_a_thing():
    """刚拿走的东西，相机里还留着它的深度：颜色是木板的，边上也不陡。SAM 没看见的东西，边上要高出自己高度的一大截才算。"""
    lab, none = np.full((H, W, 3), 70.0, np.float32), np.zeros((H, W), bool)
    ys, xs = np.mgrid[0:H, 0:W]
    away = np.hypot(xs - CU, ys - CV)
    left = 0.033 * np.exp(-((away / 16.0) ** 2))
    assert not S.has_edge(away < 17, lab, left, none, rise=0.4 * 0.033)
    assert S.has_edge(away < 17, lab, np.where(away < 17, 0.033, 0.0), none, rise=0.4 * 0.033)

"""找木板：木板挪了、转了、掉头放了，都按它现在的位置来。"""
import dataclasses
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "third_party")]

from anygrasp_real import board as B  # noqa: E402
from anygrasp_real.cameras import CameraView  # noqa: E402
from anygrasp_real.config import RIM_M, load_bench_config  # noqa: E402

CFG = load_bench_config()


def photo(dx: float, dy: float, turn: float, *, back_to_front: bool = False, hide: tuple[int, ...] = ()) -> tuple[CameraView, np.ndarray]:
    """上面那台相机看到的一块空木板：照片（木板、圆钉、桌布）和点云（木板的边按真机那样胖一圈）。hide: 被挡住的圆钉。"""
    H, W, f = 480, 640, 600.0
    T = np.eye(4)
    T[:3, :3] = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])          # 往下看，画面上方是远处
    T[:3, 3] = [0.36, -0.10, 0.68]
    view = CameraView("cam_high", "", np.zeros((H, W, 3), np.uint8), np.zeros((H, W), np.float32), f, f, W / 2, H / 2, T)
    middle, (x0, x1), (y0, y1) = B._middle(CFG), CFG.board["x_range_m"], CFG.board["y_range_m"]
    px = lambda q: np.round(view.project(np.c_[(np.asarray(q) - middle) @ B._turned(turn).T + middle + [dx, dy], np.zeros(len(q))])).astype(np.int32)       # noqa: E731
    r = RIM_M
    im = np.full((H, W, 3), (205, 200, 190), np.uint8)
    cv2.fillPoly(im, [px([[x0 - r, y0 - r], [x1 + r, y0 - r], [x1 + r, y1 + r], [x0 - r, y1 + r]])], (170, 200, 225))
    for k, c in enumerate(px(B._pads(CFG)[int(back_to_front)])):
        if k not in hide:
            cv2.circle(im, [int(v) for v in c], 5, (40, 50, 95), -1)
    im = np.clip(cv2.GaussianBlur(im, (3, 3), 0).astype(int) + np.random.default_rng(0).integers(-3, 4, im.shape), 0, 255).astype(np.uint8)
    g = np.stack(np.meshgrid(np.arange(0.0, 0.66, 0.002), np.arange(-0.33, 0.33, 0.002), indexing="ij"), -1).reshape(-1, 2)
    q = (g - middle - [dx, dy]) @ B._turned(turn) + middle
    near, far, right, left = B.FAT_M
    on = (q[:, 0] > x0 - r - near) & (q[:, 0] < x1 + r + far) & (q[:, 1] > y0 - r - right) & (q[:, 1] < y1 + r + left)
    pts = np.c_[g, np.where(on, 0.0, -float(CFG.safety["table_below_board_m"]))]
    uv = view.project(pts)
    return dataclasses.replace(view, rgb_bgr=im), pts[(uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)]


def off(p: B.Place, dx: float, dy: float, turn: float) -> tuple[float, float]:
    return float(np.hypot(p.dx - dx, p.dy - dy)), abs(float(np.degrees(p.turn - turn)))


@pytest.mark.parametrize("dx, dy, deg", [(0.0, 0.0, 0.0), (0.066, -0.021, 1.2), (0.058, 0.022, 1.5), (-0.04, 0.05, -9.0)])
@pytest.mark.parametrize("back_to_front", [False, True])
def test_finds_a_moved_board(dx, dy, deg, back_to_front):
    p = B.find_board(*photo(dx, dy, np.radians(deg), back_to_front=back_to_front), CFG)
    assert p is not None and p.exact
    mm, turn = off(p, dx, dy, np.radians(deg))
    assert mm < 0.003 and turn < 0.6


def test_pads_covered_by_things_leave_the_depth():
    p = B.find_board(*photo(0.05, -0.03, 0.05, hide=(0, 1, 2)), CFG)
    assert p is not None and not p.exact
    mm, turn = off(p, 0.05, -0.03, 0.05)
    assert mm < 0.010 and turn < 2.0


def test_nothing_but_the_table():
    view, pts = photo(0.0, 0.0, 0.0)
    pts[:, 2] = -float(CFG.safety["table_below_board_m"])
    assert B.find_board(view, pts, CFG) is None


def test_a_board_that_stays_is_not_searched_again():
    p = B.find_board(*photo(0.03, 0.01, 0.02), CFG)
    assert B.still_there(photo(0.03, 0.01, 0.02)[0], p, CFG)
    assert not B.still_there(photo(0.045, 0.01, 0.02)[0], p, CFG)
    assert not B.still_there(photo(0.03, 0.01, 0.02, hide=(0, 1, 2))[0], p, CFG)


def test_depth_alone_does_not_overrule_a_small_difference():
    here = B.Place(0.030, 0.010, 0.02, 0.7, True)
    assert B.Place(0.040, 0.000, 0.05, 0.6, False).near(here)
    assert not B.Place(0.040, 0.000, 0.02, 0.6, True).near(here)
    assert not B.Place(0.060, 0.000, 0.02, 0.6, False).near(here)


def test_the_frame_follows_the_board():
    cfg = dataclasses.replace(CFG)
    a = cfg.T_left_nominal.copy()
    cfg.place_board(0.05, -0.02, 0.1)
    assert np.allclose(cfg.T_left_nominal, a) and np.allclose(cfg.T_left_board @ cfg.T_board_left, np.eye(4))
    middle = np.array([*B._middle(cfg), 0.0, 1.0])
    assert np.allclose((np.linalg.inv(a) @ cfg.T_left_board @ middle)[:2], middle[:2] + [0.05, -0.02])
    assert np.allclose(CFG.T_left_board, CFG.T_left_nominal)          # 别处用的配置不跟着变

"""离线验证：记住空木板以后，凹槽还认得，真的东西不会被当成木板。"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from anygrasp_real.empty_board import ALIKE, EmptyBoard  # noqa: E402

RNG = np.random.default_rng(3)
GROOVE = [((150, 150), 40), ((300, 170), 34), ((220, 260), 45)]


def board() -> np.ndarray:
    """木纹加三道弧形的凹槽。"""
    grain = cv2.GaussianBlur(RNG.normal(0, 60, (480, 640)).astype(np.float32), (0, 0), 6.0, sigmaY=30.0)
    im = np.clip(np.float32([150, 180, 200]) + grain[..., None], 0, 255).astype(np.uint8)
    for at, r in GROOVE:
        cv2.ellipse(im, at, (r, r), 0, 20, 150, (90, 100, 110), 7, cv2.LINE_AA)
    return im


def around(at, r) -> np.ndarray:
    m = np.zeros((480, 640), np.uint8)
    cv2.ellipse(m, at, (r, r), 0, 20, 150, 1, 13)
    return m > 0


def shot(im: np.ndarray, dx: float = 0, dy: float = 0, deg: float = 0.0, light: float = 1.0) -> np.ndarray:
    M = cv2.getRotationMatrix2D((220, 200), deg, 1.0)
    M[:, 2] += dx, dy
    out = cv2.warpAffine(im, M, (640, 480), borderMode=cv2.BORDER_REPLICATE).astype(np.float32) * light
    return np.clip(out + RNG.normal(0, 3, im.shape), 0, 255).astype(np.uint8)


def test_grooves_stay_board_after_a_small_move(tmp_path):
    im, nothing = board(), np.zeros((480, 640), bool)
    e = EmptyBoard(tmp_path / "e.npz")
    m = around(*GROOVE[0])
    assert not e.is_board(im, m)                                  # 还没记过
    e.remember(im, nothing)
    again = EmptyBoard(tmp_path / "e.npz")                        # 重启以后还在
    assert again.is_board(shot(im), m) and again.is_board(shot(im, light=0.8), m)
    assert again.is_board(shot(im, dx=12, dy=-9), np.roll(m, (-9, 12), (0, 1)))


def test_a_real_thing_is_never_the_board(tmp_path):
    im = board()
    e = EmptyBoard(tmp_path / "e.npz")
    e.remember(im, np.zeros((480, 640), bool))
    for (x, y), (w, h), color in (((150, 170), (50, 30), (40, 40, 200)), ((400, 300), (22, 22), (30, 30, 30)), ((300, 185), (70, 24), (210, 215, 220))):
        with_it, m = im.copy(), np.zeros((480, 640), np.uint8)
        cv2.rectangle(with_it, (x - w, y - h), (x + w, y + h), color, -1)
        cv2.rectangle(m, (x - w, y - h), (x + w, y + h), 1, -1)
        assert e.alike(shot(with_it), m > 0) < ALIKE - 0.1


def test_what_the_arm_hides_keeps_the_older_picture(tmp_path):
    im, arm = board(), np.zeros((480, 640), bool)
    arm[200:, :280] = True
    e = EmptyBoard(tmp_path / "e.npz")
    e.remember(im, np.zeros((480, 640), bool))
    covered = im.copy()
    covered[arm] = 20
    e.remember(covered, arm)
    assert e.is_board(shot(im), around(*GROOVE[2])) and not e.hidden.any()
    fresh = EmptyBoard(tmp_path / "f.npz")
    fresh.remember(covered, arm)
    assert not fresh.is_board(shot(im), around(*GROOVE[2]))       # 当时被手臂挡着，不知道底下是什么

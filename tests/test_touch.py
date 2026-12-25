"""离线验证：在空木板上轻点几下，量出指尖实际比关节角算出来的高多少；没碰到、差得离谱时不采用。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real import touch  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.robot_left import Moves, RobotError  # noqa: E402

CFG = load_bench_config()


class Floor(Moves):
    """指尖碰到木板就下不去的假手臂。high(x, y): 指尖实际比算出来的高多少。"""

    def __init__(self, pipe, high) -> None:
        super().__init__()
        self.shut = 0.0                     # 手指最多合到这个读数
        self.pipe, self.high, self.q, self.w, self.lowest = pipe, high, CFG.left_arm.look.copy(), 0.095, 1.0
        self._last_cmd, self._grip_target_m = self.q.copy(), 0.095

    def __enter__(self):
        return self

    def __exit__(self, *_) -> None:
        pass

    def read(self):
        return self.q.copy(), self.w

    def _check_stop(self) -> None:
        pass

    def hold_here(self) -> None:
        self._last_cmd = self.q.copy()

    def _tick(self, q):
        self._last_cmd = np.array(q)
        self.w += float(np.clip(max(self._grip_target_m, self.shut) - self.w, -0.003, 0.003))
        x, y = self.pipe._tip(q)[:2]
        if self.pipe._fingertip_height(q) + self.high(x, y) >= 0.0:
            self.q = self._last_cmd
        self.lowest = min(self.lowest, self.pipe._fingertip_height(self.q) + self.high(x, y))
        return self.read()


def camera(y_max):
    """俯拍的假相机：木板坐标 y 比 y_max 大的地方在画面左边以外。"""
    return SimpleNamespace(depth_m=np.zeros((480, 640)), project=lambda p: np.column_stack([1000.0 * (y_max - touch.apply(CFG.T_board_left, p)[:, 1]), np.full(len(p), 240.0)]))


def measure(high, tmp_path, monkeypatch, things=(), y_max=0.3):
    said: list[str] = []
    monkeypatch.setattr(touch, "FILE", tmp_path / "touch.json")
    monkeypatch.setattr(touch, "surroundings", lambda *a: np.array([[0.0, 0.6, 0.3], *things], dtype=np.float64))
    pipe = touch.Touch(CFG, snap=lambda n: {"cam_high": camera(y_max)}, mind=SimpleNamespace(ask=None), read_pose=lambda: (CFG.left_arm.look, 0.095), new_run_dir=None, log=said.append)
    arm = Floor(pipe, high)
    pipe.open_arm, pipe._wait, pipe.see = lambda speed: arm, lambda x, arm=None: x, lambda arm: None
    return pipe, arm, said


@pytest.mark.parametrize("lift", [0.0, 0.008, -0.004])
def test_measures_the_real_height(lift, tmp_path, monkeypatch):
    pipe, arm, said = measure(lambda x, y: lift, tmp_path, monkeypatch)
    out = pipe.level()
    assert abs(out.lift_m - lift) < 0.0012 and len(out.spots) == touch.ENOUGH and abs(touch.Level.load(tmp_path / "touch.json") - out.lift_m) < 1e-9
    np.testing.assert_allclose(arm.q, CFG.left_arm.look, atol=1e-6)                    # 点完回到拍照位，手指张开
    assert arm.w > 0.09 and arm.lowest > -1e-9


def test_keeps_away_from_things_on_the_board(tmp_path, monkeypatch):
    pipe, *_ = measure(lambda x, y: 0.005, tmp_path, monkeypatch)
    x, y, _ = pipe.level().spots[0]                                                     # 原来第一个会点的地方，放上一个东西
    block = np.repeat(touch.apply(CFG.T_left_board, np.array([[x, y, 0.03]])), 20, axis=0) + np.random.default_rng(0).normal(0, 0.004, (20, 3))
    pipe, *_ = measure(lambda x, y: 0.005, tmp_path, monkeypatch, things=block)
    spots = np.array(pipe.level().spots)[:, :2]
    assert np.linalg.norm(spots - [x, y], axis=1).min() > touch.BARE_M - 0.015


def test_only_presses_where_the_camera_sees(tmp_path, monkeypatch):
    before = np.array(measure(lambda x, y: 0.005, tmp_path, monkeypatch)[0].level().spots)[:, 1]
    spots = np.array(measure(lambda x, y: 0.005, tmp_path, monkeypatch, y_max=0.078)[0].level().spots)[:, 1]
    assert before.max() + touch.BARE_M > 0.078 >= spots.max() + touch.BARE_M              # 木板左边 4 厘米拍不到：那边可能有东西，看不见


def test_uneven_or_missing_board_is_not_used(tmp_path, monkeypatch):
    pipe, *_ = measure(lambda x, y: 0.0 if y > 0.0 else 0.012, tmp_path, monkeypatch)
    with pytest.raises(RobotError, match="差得太多"):
        pipe.level()
    pipe, arm, _ = measure(lambda x, y: 1.0, tmp_path, monkeypatch)                     # 一直没碰到：到最低处就停，不会一直往下
    with pytest.raises(RobotError, match="不够"):
        pipe.level()
    assert arm.lowest > 1.0 - touch.BELOW_M - 0.002 and touch.Level.load(tmp_path / "touch.json") == 0.0


def test_spots_follow_the_board(tmp_path, monkeypatch):
    pipe, *_ = measure(lambda x, y: 0.006, tmp_path, monkeypatch)
    pipe.see = lambda arm: pipe.cfg.place_board(0.06, -0.02, 0.1)                       # 认出来木板挪了 6 厘米、转了一点
    out = pipe.level()
    (x0, x1), (y0, y1) = CFG.board["x_range_m"], CFG.board["y_range_m"]
    assert abs(out.lift_m - 0.006) < 0.0012 and all(x0 < x < x1 and y0 < y < y1 for x, y, _ in out.spots)
    spots = np.array(out.spots)[:, :2]
    assert min(np.linalg.norm(a - b) for i, a in enumerate(spots) for b in spots[:i]) > 0.08       # 三个点离得够开


def test_does_not_press_down_with_something_in_the_hand(tmp_path, monkeypatch):
    pipe, arm, _ = measure(lambda x, y: 0.0, tmp_path, monkeypatch)
    arm.shut = 0.020
    with pytest.raises(RobotError, match="夹着东西"):
        pipe.level()
    np.testing.assert_allclose(arm.q, CFG.left_arm.look, atol=1e-6)
    assert arm.w < 0.021 and not (tmp_path / "touch.json").exists()                     # 没往下伸，也没松手

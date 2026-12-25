"""找木板现在在哪：木板可以挪动，不用每次都摆回标定时的位置。

板面比桌面高约 4 厘米，从上往下看深度，哪里是板面、哪里是桌面分得很清楚。拿一个和木板一样大的长方形去对：
框里面应该是板面，框外面一圈应该是桌面，对得最齐的地方就是木板。板上堆满东西也不要紧，露出来的边和角就够用。
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np

from .config import RIM_M, BenchConfig

CELL_M, PAD_M = 0.004, 0.22                # 俯视图一格多大；比标定的木板往外多看多远
LEVEL_M, TABLE_M = 0.010, 0.014            # 离板面、桌面这么近才算
BLUR_M, RING_M = 0.008, 0.032              # 边缘这么宽的地方深度不准，不看；框外看到多远
MOST_M, MOST_DEG = 0.16, 16.0              # 最多找这么远、转这么多
SURE = 0.25                                # 对得不如这么齐，就当没看清
STAY_M, STAY_DEG = 0.008, 1.5              # 和现在用的位置差不到这么多，就不改（深度本来就有这么大的抖动）


@dataclasses.dataclass(frozen=True)
class Place:
    """木板比标定时挪了多少（标定的木板坐标系，绕木板中心转）。"""

    dx: float = 0.0
    dy: float = 0.0
    turn: float = 0.0
    fit: float = 0.0           # 对得多齐，-1~1

    def near(self, other: Place) -> bool:
        return float(np.hypot(self.dx - other.dx, self.dy - other.dy)) < STAY_M and abs(np.degrees(self.turn - other.turn)) < STAY_DEG


def _from_above(pts: np.ndarray, cfg: BenchConfig) -> tuple[np.ndarray, np.ndarray]:
    """俯视图：露出板面的格子是 1，露出桌面的是 -1，别的（东西、空白）是 0。返回 (图, 左下角)。"""
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    lo = np.array([x0 - PAD_M, y0 - PAD_M])
    n = np.ceil((np.array([x1 + PAD_M, y1 + PAD_M]) - lo) / CELL_M).astype(int)
    ij = np.floor((pts[:, :2] - lo) / CELL_M).astype(int)
    ok = ((ij >= 0) & (ij < n)).all(1)
    k, z = ij[ok, 0] * n[1] + ij[ok, 1], pts[ok, 2]
    count = lambda m: np.bincount(k[m], minlength=int(n.prod())).astype(np.float32)        # noqa: E731
    return np.sign(count(np.abs(z) < LEVEL_M) - count(np.abs(z + float(cfg.safety["table_below_board_m"])) < TABLE_M)).reshape(n), lo


def _fit(seen: np.ndarray, lo: np.ndarray, middle: np.ndarray, half: np.ndarray, at: np.ndarray, step_m: float) -> np.ndarray:
    """木板在 at (N, 3) 的每个位置时，对得有多齐 (N,)。"""
    gx, gy = (np.arange(-h - RING_M, h + RING_M + 1e-9, step_m) for h in half)
    G = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
    out = (np.abs(G) - half).max(1)
    want = np.where(out < -BLUR_M, 1.0, np.where(out > BLUR_M, -1.0, 0.0))
    G, want = G[want != 0], want[want != 0]
    c, s = np.cos(at[:, 2:]), np.sin(at[:, 2:])
    i = np.floor((middle[0] + at[:, :1] + c * G[:, 0] - s * G[:, 1] - lo[0]) / CELL_M).astype(int)
    j = np.floor((middle[1] + at[:, 1:2] + s * G[:, 0] + c * G[:, 1] - lo[1]) / CELL_M).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < seen.shape[0]) & (j < seen.shape[1])
    got = np.where(ok, seen[np.clip(i, 0, seen.shape[0] - 1), np.clip(j, 0, seen.shape[1] - 1)], 0.0)
    return got @ want / len(want)


def find_board(pts: np.ndarray, cfg: BenchConfig) -> Place | None:
    """木板现在在哪；看不清返回 None。pts: 上面那台相机看到的点，在标定的木板坐标系里，手臂的点先去掉。"""
    seen, lo = _from_above(pts, cfg)
    x, y = np.array(cfg.board["x_range_m"]), np.array(cfg.board["y_range_m"])
    middle, half = np.array([x.mean(), y.mean()]), np.array([np.ptp(x), np.ptp(y)]) / 2 + RIM_M
    far, turn = np.arange(-MOST_M, MOST_M + 1e-9, 0.016), np.radians(np.arange(-MOST_DEG, MOST_DEG + 1e-9, 4.0))
    at = np.array(list(itertools.product(far, far, turn)))
    best = at[np.argmax(_fit(seen, lo, middle, half, at, 0.016))]
    fit = 0.0
    for d, a, step in ((0.008, 2.0, 0.010), (0.004, 1.0, 0.008), (0.002, 0.5, 0.006)):
        k = np.arange(-2, 3)
        at = best + np.array(list(itertools.product(k * d, k * d, np.radians(k * a))))
        score = _fit(seen, lo, middle, half, at, step)
        best, fit = at[np.argmax(score)], float(score.max())
    return Place(float(best[0]), float(best[1]), float(best[2]), fit) if fit > SURE else None

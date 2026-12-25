"""把一串关节路径点变成一条不停顿的运动：拐角磨圆，按限速和限加速度算好每一刻该在哪。

路径本身只由路径点和拐角大小决定，和快慢无关，所以规划时查过不碰东西的路，用多快走都是同一条路。
"""

from __future__ import annotations

import dataclasses

import numpy as np

STEP_RAD = 0.01            # 路径上每隔多远取一个点
CORNER_RAD = 0.35          # 拐角最多提前这么多开始转弯
FEWEST = 8                 # 一段路至少分成这么多小段
SMOOTH_S = 0.12            # 速度曲线再平滑这么久，加减速不突然


def _far(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(np.asarray(b) - np.asarray(a)).max())


def corner(a: np.ndarray, b: np.ndarray, c: np.ndarray, size: float) -> np.ndarray:
    """折线 a → b → c 在 b 处的圆弧（密集的点，含两端）。最多用掉两边各一半；太小时返回空。"""
    r = min(size, 0.5 * _far(a, b), 0.5 * _far(b, c))
    if r < 1e-3:
        return np.zeros((0, len(b)))
    enter, leave = b + (a - b) * (r / _far(a, b)), b + (c - b) * (r / _far(b, c))
    u = np.linspace(0.0, 1.0, max(4, int(np.ceil(2.0 * r / STEP_RAD))) + 1)[:, None]
    return (1 - u) ** 2 * enter + 2 * u * (1 - u) * b + u**2 * leave


def rounded(points: list[np.ndarray], corner_rad: float | list[float] = CORNER_RAD) -> np.ndarray:
    """把折线的拐角换成圆滑的弧，返回密集的路径点 (N, 6)。corner_rad 可以给每个中间点单独指定。"""
    P = [np.asarray(p, dtype=np.float64) for p in points]
    sizes = list(corner_rad) if isinstance(corner_rad, (list, tuple, np.ndarray)) else [float(corner_rad)] * max(len(P) - 2, 0)
    keep = [0] + [i for i in range(1, len(P)) if _far(P[i - 1], P[i]) > 1e-4]
    sizes = [0.0, *sizes, 0.0]
    P, sizes = [P[i] for i in keep], [sizes[min(i, len(sizes) - 1)] for i in keep]
    out, at = [P[0][None]], P[0]

    def line(to: np.ndarray) -> None:
        n = max(1, int(np.ceil(_far(at, to) / STEP_RAD)))
        out.append(at + (to - at) * (np.arange(1, n + 1)[:, None] / n))

    for i in range(1, len(P) - 1):
        arc = corner(P[i - 1], P[i], P[i + 1], sizes[i])
        to = arc[0] if len(arc) else P[i]
        if _far(at, to) > 1e-6:
            line(to)
        out.append(arc[1:])
        at = arc[-1] if len(arc) else to
    if len(P) > 1 and _far(at, P[-1]) > 1e-9:
        line(P[-1])
    return np.concatenate(out)


@dataclasses.dataclass
class Motion:
    """一条算好时间的运动。at(t) 是 t 秒时该在的关节角。"""

    path: np.ndarray           # (N, 6)
    s: np.ndarray              # 每个点走过的距离（变化最大的关节乘上它的 weight，rad）
    t: np.ndarray              # 每个点的时刻（平滑之前）
    smooth_s: float

    @property
    def seconds(self) -> float:
        return float(self.t[-1]) + self.smooth_s

    def distance(self, t: np.ndarray | float) -> np.ndarray:
        """t 时刻走了多远：把速度曲线在 smooth_s 秒的窗口里取平均，路径不变，只是加减速更柔和。"""
        ago = np.linspace(-self.smooth_s, 0.0, 13)
        return np.interp(np.asarray(t, dtype=np.float64)[..., None] + ago, self.t, self.s).mean(-1)

    def at(self, t: np.ndarray | float) -> np.ndarray:
        s = self.distance(t)
        return np.stack([np.interp(s, self.s, self.path[:, j]) for j in range(self.path.shape[1])], axis=-1)

    def when(self, k: int) -> float:
        """走到第 k 个路径点大约是什么时候。"""
        return float(self.t[k]) + 0.5 * self.smooth_s


def timed(path: np.ndarray, speed: float | np.ndarray, accel: float, smooth_s: float = SMOOTH_S, weight: np.ndarray | float = 1.0) -> Motion:
    """按最快的走法给路径排时间：每个关节不超过 speed（rad/s）和 accel（rad/s²），两头静止。speed 可以给每个点单独指定。

    weight: 每个关节再慢几倍，比如 1.5 就是速度、加速度都只用三分之二。
    """
    path, w = np.asarray(path, dtype=np.float64), np.broadcast_to(np.asarray(weight, dtype=np.float64), np.shape(path)[1])
    limit = np.broadcast_to(np.asarray(speed, dtype=np.float64), len(path))
    ds = np.abs(np.diff(path, axis=0) * w).max(1) if len(path) > 1 else np.zeros(0)
    if len(ds) and (ds.max() > 2.5 * STEP_RAD or len(ds) < FEWEST):          # 隔得太远，或者点太少：中间补上点。两头速度都是 0，中间没有点就永远走不完
        n = np.maximum(int(np.ceil(FEWEST / len(ds))), np.ceil(ds / STEP_RAD)).astype(int)
        at = np.concatenate([*(i + np.arange(k) / k for i, k in enumerate(n)), [len(ds)]])
        path, limit = np.stack([np.interp(at, np.arange(len(path)), p) for p in path.T], axis=1), np.interp(at, np.arange(len(path)), limit)
        ds = np.abs(np.diff(path, axis=0) * w).max(1)
    keep = np.r_[True, ds > 1e-9]
    path, ds, limit = path[keep], ds[ds > 1e-9], limit[keep].copy()
    if not len(ds):
        return Motion(path, np.zeros(1), np.zeros(1), 0.0)
    s = np.r_[0.0, np.cumsum(ds)]
    way = np.diff(path, axis=0) * w / ds[:, None]
    bend = np.abs(np.diff(way, axis=0)).max(1) / (0.5 * (ds[1:] + ds[:-1]))        # 每走 1 rad，方向变多少
    limit[1:-1] = np.minimum(limit[1:-1], np.sqrt(accel / np.maximum(bend, 1e-6)))
    v = limit.copy()
    v[0] = v[-1] = 0.0
    for i in range(1, len(v)):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * accel * ds[i - 1]))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * accel * ds[i]))
    t = np.r_[0.0, np.cumsum(2.0 * ds / np.maximum(v[1:] + v[:-1], 1e-6))]
    return Motion(path, s, t, float(min(smooth_s, 0.5 * t[-1])))

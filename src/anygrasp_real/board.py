"""找木板现在在哪：木板可以挪动，不用每次都摆回标定时的位置。

先看深度：板面比桌面高约 4 厘米，从上往下看，拿一个和木板一样大的长方形去对，框里面应该是板面，框外面一圈应该是桌面。
板上堆满东西也不要紧，露出来的边就够用，但只准到 1 厘米左右。再照着木板四角的棕色圆钉对准，准到 2 毫米以内。
"""

from __future__ import annotations

import dataclasses
import itertools

import cv2
import numpy as np

from .cameras import CameraView
from .config import RIM_M, BenchConfig

CELL_M, PAD_M = 0.004, 0.22                # 俯视图一格多大；比标定的木板往外多看多远
LEVEL_M, TABLE_M = 0.010, 0.014            # 离板面、桌面这么近才算
BLUR_M, RING_M = 0.008, 0.032              # 边缘这么宽的地方不看；框外看到多远
FAT_M = (-0.006, 0.028, 0.012, 0.0)        # 深度里的木板比真的胖：近、远、右、左各胖这么多（照着圆钉在真机照片上量的）
MOST_M, MOST_DEG = 0.16, 16.0              # 最多找这么远、转这么多
SURE = 0.25                                # 对得不如这么齐，就当没看清
PAD_PX, PAD_GAP_M = 48, 0.005              # 在圆钉该在的地方周围找这么远；圆钉之间的距离差到这么多，就不是同一块木板上的
PAD_FAR_M, PAD_DEG = 0.035, 6.0            # 圆钉和深度说的最多差这么多
WORSE = 0.06                               # 照着圆钉放，深度却明显不齐，那就是认错了圆钉


@dataclasses.dataclass(frozen=True)
class Place:
    """木板比标定时挪了多少（标定的木板坐标系，绕木板中心转）。"""

    dx: float = 0.0
    dy: float = 0.0
    turn: float = 0.0
    fit: float = 0.0           # 深度对得多齐，-1~1
    exact: bool = False        # 是照着圆钉对准的；不是的话只看了深度

    def near(self, other: Place) -> bool:
        """和 other 差得不多，在自己量不准的范围里。"""
        far, deg = (0.004, 0.7) if self.exact else (0.018, 3.5)
        return float(np.hypot(self.dx - other.dx, self.dy - other.dy)) < far and abs(np.degrees(self.turn - other.turn)) < deg


def _middle(cfg: BenchConfig) -> np.ndarray:
    return np.array([np.mean(cfg.board["x_range_m"]), np.mean(cfg.board["y_range_m"])])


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


def _fit(seen: np.ndarray, lo: np.ndarray, cfg: BenchConfig, at: np.ndarray, step_m: float) -> np.ndarray:
    """木板在 at (N, 3) 的每个位置时，深度对得有多齐 (N,)。"""
    middle, half = _middle(cfg), np.array([np.ptp(cfg.board["x_range_m"]), np.ptp(cfg.board["y_range_m"])]) / 2 + RIM_M
    a, b = -half - [FAT_M[0], FAT_M[2]], half + [FAT_M[1], FAT_M[3]]
    G = np.stack(np.meshgrid(*(np.arange(p - RING_M, q + RING_M + 1e-9, step_m) for p, q in zip(a, b)), indexing="ij"), -1).reshape(-1, 2)
    out = np.maximum(a - G, G - b).max(1)
    want = np.where(out < -BLUR_M, 1.0, np.where(out > BLUR_M, -1.0, 0.0))
    G, want = G[want != 0], want[want != 0]
    c, s = np.cos(at[:, 2:]), np.sin(at[:, 2:])
    i = np.floor((middle[0] + at[:, :1] + c * G[:, 0] - s * G[:, 1] - lo[0]) / CELL_M).astype(int)
    j = np.floor((middle[1] + at[:, 1:2] + s * G[:, 0] + c * G[:, 1] - lo[1]) / CELL_M).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < seen.shape[0]) & (j < seen.shape[1])
    got = np.where(ok, seen[np.clip(i, 0, seen.shape[0] - 1), np.clip(j, 0, seen.shape[1] - 1)], 0.0)
    return got @ want / len(want)


def _brown_spots(view: CameraView, at: np.ndarray) -> np.ndarray:
    """(N, 2) 板面上 at (K, 2) 附近的棕色小圆点在哪。"""
    H, W = view.rgb_bgr.shape[:2]
    uv, disc = [], cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for u, v in np.round(view.project(np.c_[at, np.zeros(len(at))])).astype(int):
        x0, x1, y0, y1 = max(0, u - PAD_PX), min(W, u + PAD_PX + 1), max(0, v - PAD_PX), min(H, v + PAD_PX + 1)
        if x1 - x0 < 20 or y1 - y0 < 20:
            continue
        part = np.ascontiguousarray(view.rgb_bgr[y0:y1, x0:x1])
        lab, wood = (cv2.cvtColor(p.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB) for p in (part, cv2.medianBlur(part, 31)))
        spot = (wood[..., 0] - lab[..., 0] > 11) & (lab[..., 1] - wood[..., 1] > 3.5) & (lab[..., 0] > 12)
        _, _, box, middle = cv2.connectedComponentsWithStats(cv2.morphologyEx(spot.astype(np.uint8), cv2.MORPH_OPEN, disc))       # 细长的边框、影子去掉
        uv += [c + [x0, y0] for (_, _, w, h, area), c in zip(box[1:], middle[1:]) if 18 <= area <= 190 and 0.5 < w / h < 2.0 and area > 0.5 * w * h]
    if not uv:
        return np.zeros((0, 2))
    uv = np.array(uv)
    ray = np.c_[(uv[:, 0] - view.cx) / view.fx, (uv[:, 1] - view.cy) / view.fy, np.ones(len(uv))] @ view.T_left_cam[:3, :3].T
    o = view.T_left_cam[:3, 3]
    return (o - ray * (o[2] / ray[:, 2])[:, None])[:, :2]


def _turned(turn: float) -> np.ndarray:
    return np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])


def _pads(cfg: BenchConfig) -> list[np.ndarray]:
    """圆钉在木板上的位置：照原来那样放的，和掉头放的。"""
    pads = np.asarray(cfg.board.get("pads_xy_m", []), dtype=np.float64).reshape(-1, 2)
    return [pads, 2.0 * np.asarray(cfg.board["wood_centre_xy_m"]) - pads] if len(pads) >= 2 else []


def _by_pads(view: CameraView, rough: Place, cfg: BenchConfig, pads: np.ndarray) -> np.ndarray | None:
    """照着四角的圆钉对准：返回 (dx, dy, turn)；看到的不到两个、或者对不上，返回 None。"""
    middle = _middle(cfg)
    pads = pads - middle
    spots = _brown_spots(view, pads @ _turned(rough.turn).T + middle + [rough.dx, rough.dy]) - middle
    best, found = (1, 0.0), None
    for (a, b), (i, j) in itertools.product(itertools.combinations(range(len(pads)), 2), itertools.permutations(range(len(spots)), 2)):
        u, w = pads[b] - pads[a], spots[j] - spots[i]
        turn = float(np.arctan2(u[0] * w[1] - u[1] * w[0], u @ w))
        move = (spots[i] + spots[j] - (pads[a] + pads[b]) @ _turned(turn).T) / 2
        if abs(np.hypot(*u) - np.hypot(*w)) > PAD_GAP_M or abs(np.degrees(turn - rough.turn)) > PAD_DEG or np.hypot(*(move - [rough.dx, rough.dy])) > PAD_FAR_M:
            continue
        gap = np.linalg.norm((pads @ _turned(turn).T + move)[:, None] - spots[None], axis=2)
        k = np.flatnonzero(gap.min(1) < PAD_GAP_M)
        key = (len(k), -float(gap.min(1)[k].sum()))
        if key > best:
            best, found = key, (k, gap[k].argmin(1))
    if found is None:
        return None
    p, q = pads[found[0]], spots[found[1]]
    A, B = p - p.mean(0), q - q.mean(0)
    turn = float(np.arctan2((A[:, 0] * B[:, 1] - A[:, 1] * B[:, 0]).sum(), (A * B).sum()))
    return np.array([*(q.mean(0) - p.mean(0) @ _turned(turn).T), turn])


def still_there(view: CameraView, last: Place, cfg: BenchConfig) -> bool:
    """圆钉还都在上次的地方：木板没动，不用再找。"""
    return last.exact and any((p := _by_pads(view, last, cfg, pads)) is not None and Place(*p, exact=True).near(last) for pads in _pads(cfg))


def find_board(view: CameraView, pts: np.ndarray, cfg: BenchConfig) -> Place | None:
    """木板现在在哪；看不清返回 None。view: 上面那台相机，位姿换到标定的木板坐标系；pts: 它看到的点，手臂的点先去掉。"""
    seen, lo = _from_above(pts, cfg)
    far, turn = np.arange(-MOST_M, MOST_M + 1e-9, 0.016), np.radians(np.arange(-MOST_DEG, MOST_DEG + 1e-9, 4.0))
    at = np.array(list(itertools.product(far, far, turn)))
    best, fit = at[np.argmax(_fit(seen, lo, cfg, at, 0.016))], 0.0
    for d, a, step in ((0.008, 2.0, 0.010), (0.004, 1.0, 0.008), (0.002, 0.5, 0.006)):
        k = np.arange(-2, 3)
        at = best + np.array(list(itertools.product(k * d, k * d, np.radians(k * a))))
        score = _fit(seen, lo, cfg, at, step)
        best, fit = at[np.argmax(score)], float(score.max())
    if fit < SURE:
        return None
    rough = Place(*(float(v) for v in best), fit)
    exact = [p for pads in _pads(cfg) if (p := _by_pads(view, rough, cfg, pads)) is not None]
    if not exact:
        return rough
    score = _fit(seen, lo, cfg, np.array(exact), 0.006)         # 是照原来那样放的还是掉了头，看深度和哪个更对得上
    return Place(*(float(v) for v in exact[int(np.argmax(score))]), float(score.max()), True) if score.max() > fit - WORSE else rough

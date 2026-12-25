"""任意物体抓取生成（不靠类别、不靠训练数据）。

1. 把看到的表面沿竖直方向填实到板面，得到物体的实体体素（看不到的侧壁按竖直处理，偏保守）；
2. 枚举开合方向 × 倾角 × 横向位置 × 下探深度，每个切面里找出能被两指跨住的一段材料
   （整个物体、把手、杯沿、支架都行，所以比夹爪宽的物体也能抓边缘）；
3. 用真实手指/掌面/腕部相机的外形检查放不放得下（旁边挤着别的东西时手指少张一点），用接触面的法向、面积、对齐和重心判断夹不夹得稳；
4. 用物理仿真训练的网络给每个抓法打分，离旁边的东西太近的打折，从好到坏排序。

全部在木板坐标系里算（z=0 是木板上表面）；只有判断手臂够不够得到时才换到 left_base。
"""

from __future__ import annotations

import dataclasses
import functools
import json
from pathlib import Path

import cv2
import numpy as np

from .collision import Cloud, FINGER_OBSTACLE_GAP_M, TIGHT_BODY_M, TIGHT_FINGER_M, hand_points
from .config import BenchConfig, apply
from .grasp_net import grasp_net
from .kinematics import TCP_Z_M, TIP_Z_M, PiperKinematics
from .segment import SeenSpace

# 手指外形（由 link7/link8 碰撞网格量得，单位米）：d = 离指尖平面的距离
_D = np.array([0.000, 0.008, 0.020, 0.035, 0.048, 0.062, 0.071])
_HALF_X = np.array([0.0110, 0.0128, 0.0150, 0.0178, 0.0210, 0.0258, 0.0280])   # 横向半宽
_THICK_Y = np.array([0.0055, 0.0068, 0.0092, 0.0125, 0.0165, 0.0212, 0.0245])  # 从内侧面向外的厚度
PALM_D = 0.071            # 掌面离指尖
CAMERA_D = 0.094          # 腕部相机支架离指尖
MAX_OPEN_M = 0.095
MAX_WIDTH_M = 0.086
_BIN = 0.004
SIDES_M = (0.015, 0.012, 0.009, 0.0065, 0.0045)        # 伸下去时每侧比物体宽出多少：能宽就宽，挤的时候窄一点


# 角度为度，长度为毫米，面积为平方毫米
FEATURES = ("slope_x", "slope_d", "skew_x", "skew_d", "area", "lever", "width", "margin", "depth", "off_x", "span_x", "span_d", "engage", "tilt", "tip_h", "top", "hidden", "fill", "unseen")


PATCH_X = np.linspace(-0.015, 0.015, 7)                 # 打分网络看的局部范围（夹爪坐标系）：手指宽度方向
PATCH_Y = np.arange(-16, 17) * 0.004                    # 开合方向，两侧各 64 mm
PATCH_D = np.arange(-3, 17) * 0.004                     # 从指尖以下 12 mm 到掌面
VIEW = (np.arange(28) - 13.5) * 0.008                   # 打分网络看的俯视范围：以指尖为中心、顺着开合方向，22 cm 见方


def _finger_unseen(space: SeenSpace, top_z: float, R: np.ndarray, tip: np.ndarray, opening: np.ndarray) -> np.ndarray:
    """两根手指张开时要占的空间里，相机没看到过的比例（取较差的一根）。比物体还高的部分不算。"""
    x, y, d = _finger_samples()
    out = []
    for sgn in (1.0, -1.0):
        loc = np.stack([np.broadcast_to(x, (len(R), 15)), sgn * (opening[:, None] / 2.0 + y), np.broadcast_to(-d, (len(R), 15))], axis=-1)
        p = tip[:, None] + loc @ np.swapaxes(R, 1, 2)
        bad = space.unknown(p.reshape(-1, 3)).reshape(len(R), 15) & (p[..., 2] < top_z + 0.005)
        out.append(bad.mean(axis=1))
    return np.maximum(*out)


def finger_lowest_z(R: np.ndarray, tip: np.ndarray, opening_m: np.ndarray | float) -> np.ndarray:
    """两根手指（含指尖角点）离地最低的高度。R: (..., 3, 3) 列为 link6 的 x/y/z，tip: (..., 3) 指尖中点。"""
    R, tip = np.asarray(R, dtype=np.float64), np.asarray(tip, dtype=np.float64)
    half = np.asarray(opening_m, dtype=np.float64) / 2.0
    low = None
    for d, hx, th in zip(_D[:4], _HALF_X[:4], _THICK_Y[:4]):
        z = tip[..., 2] - np.abs(R[..., 2, 0]) * hx - np.abs(R[..., 2, 1]) * (half + th) - d * R[..., 2, 2]
        low = z if low is None else np.minimum(low, z)
    return low


def worth(score, stir, fall):
    """一种抓法划不划算：抓不起来只是白跑一趟，把东西弄下木板就捡不回来了，碰动别的要重新认一遍。"""
    return score - 2.0 * fall - 0.1 * stir


@dataclasses.dataclass
class Around:
    """物体周围的情况（木板坐标系），打分时用：挨着什么、上面压着什么、离木板边多远。"""

    points: np.ndarray                                  # 别的物体的表面 (N, 3)
    board: tuple[float, float, float, float]            # 木板的边 x0、x1、y0、y1，出了这里就掉下去了
    base_xy: np.ndarray                                 # 手臂底座在哪：搬走时是绕着它转的


@dataclasses.dataclass
class Evaluated:
    """一批抓取的评估结果（数组长度都等于抓取数）。"""

    ok: np.ndarray
    score: np.ndarray
    tip: np.ndarray          # (C, 3) 居中后的指尖中点
    width: np.ndarray
    opening: np.ndarray
    angle_deg: np.ndarray    # 接触面偏离开合方向的角度
    camera_ok: np.ndarray    # (C, 2) 腕部相机在 -x / +x 一侧时是否不碰物体、不碰旁边的东西
    feat: np.ndarray         # (C, F) 打分用的特征，列名见 FEATURES


class _Heights:
    """俯视的格子里，东西离板面多高；空着的地方和格子外面都是 0。"""

    def __init__(self, grid: np.ndarray, origin: np.ndarray, cell: float) -> None:
        self.origin, self.cell = origin.astype(np.float32), cell
        self.n, self.m = grid.shape[0] + 2, grid.shape[1] + 2          # 外面补一圈空的，查到外面去的都落在这一圈
        pad = np.pad(grid, 1)
        self._flat, self._eroded = pad.ravel(), cv2.erode(pad, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE).ravel()
        self._solid = np.where(self._flat > 0.0, self._flat, np.float32(-9.0))

    def _at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        i, j = (np.clip(np.floor((np.asarray(v, dtype=np.float32) - o) / self.cell) + 1.0, 0.0, n - 1.0) for v, o, n in ((x, self.origin[0], self.n), (y, self.origin[1], self.m)))
        return (i * self.m + j).astype(np.int32)

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self._flat[self._at(x, y)]

    def solid(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """空着的地方算作很低很低，减一减就知道不在里面。"""
        return self._solid[self._at(x, y)]

    def eroded(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """边上去掉一格以后的高度。"""
        return self._eroded[self._at(x, y)]


class ObjectSolid:
    """由可见表面填实得到的物体体素边界。"""

    def __init__(self, pts: np.ndarray, board_z: float = 0.0, hidden: np.ndarray | None = None, space: SeenSpace | None = None, around: Around | None = None) -> None:
        self.board_z = float(board_z)
        self.space, self.around = space, around
        n_seen = len(pts)
        if hidden is not None and len(hidden):
            pts = np.vstack([pts, hidden])
        lo, hi = np.percentile(pts, 0.5, axis=0), np.percentile(pts, 99.5, axis=0)
        # 体素大小按表面积定，边界体素保持在 2500 个左右：小物体更细，高大物体不拖慢
        foot = len(np.unique(np.floor(pts[:, :2] / 0.004).astype(int), axis=0)) * 0.004**2
        area = foot + 2.0 * float(hi[0] - lo[0] + hi[1] - lo[1]) * float(max(hi[2] - self.board_z, 0.002))
        self.cell = c = float(np.clip(np.sqrt(area / 2500.0), 0.0020, 0.0045))
        ij = np.floor((pts[:, :2] - lo[:2]) / c).astype(int) + 3
        shape = tuple(np.floor((hi[:2] - lo[:2]) / c).astype(int) + 7)
        good = np.all((ij >= 1) & (ij < np.array(shape) - 1), axis=1)
        seen_cell = np.zeros(shape, dtype=np.uint8)
        k = ij[:n_seen][good[:n_seen]]
        seen_cell[k[:, 0], k[:, 1]] = 1
        seen_cell = cv2.morphologyEx(seen_cell, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
        ij, z = ij[good], pts[good, 2]
        flat = ij[:, 0] * shape[1] + ij[:, 1]
        order = np.lexsort((z, flat))
        flat, z = flat[order], z[order]
        cells, start, count = np.unique(flat, return_index=True, return_counts=True)
        H = np.zeros(shape[0] * shape[1], dtype=np.float32)
        # 每格取第 80 百分位高度：不被单个飞点抬高，也不被边缘混合像素拉低
        H[cells] = z[start + np.minimum(count - 1, (0.8 * count).astype(int))] - self.board_z
        H = np.clip(H.reshape(shape), 0.0, None)

        have = (H > 0.0008).astype(np.uint8)
        filled = cv2.morphologyEx(have, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        near = cv2.blur(H, (3, 3)) / np.maximum(cv2.blur(have.astype(np.float32), (3, 3)), 1e-3)
        H = np.where((filled > 0) & (have == 0), near, H).astype(np.float32)
        n, lab, stat, _ = cv2.connectedComponentsWithStats((H > 0.0008).astype(np.uint8), connectivity=8)
        for k in range(1, n):
            if stat[k, cv2.CC_STAT_AREA] < 4:
                H[lab == k] = 0.0
        self.height_map = H
        self.origin = lo[:2] - 3 * c
        self.top = float(np.percentile(H[H > 0], 97)) if (H > 0).any() else 0.0

        self.dz = dz = float(np.clip(self.top / 3.0, 0.0012, c))
        nz = max(1, int(np.ceil(H.max() / dz)))
        zc = (np.arange(nz) + 0.5) * dz
        occ = zc[None, None] < H[..., None]
        if not occ.any():
            self.V = np.zeros((0, 3), dtype=np.float32)
            self.hidden = np.zeros(0, dtype=bool)
            self.com = np.zeros(3)
            return
        pad = np.pad(occ, ((1, 1), (1, 1), (0, 1)), constant_values=False)
        core = pad[1:-1, 1:-1, :-1]
        inner = (
            pad[:-2, 1:-1, :-1] & pad[2:, 1:-1, :-1] & pad[1:-1, :-2, :-1] & pad[1:-1, 2:, :-1] & pad[1:-1, 1:-1, 1:]
        )
        ix, iy, iz = np.nonzero(core & ~inner)
        self.V = np.column_stack(
            [self.origin[0] + (ix + 0.5) * c, self.origin[1] + (iy + 0.5) * c, self.board_z + zc[iz]]
        ).astype(np.float32)
        self.hidden = ~seen_cell[ix, iy]          # 假想的（被手臂挡住的）体素
        jx, jy, jz = np.nonzero(core)
        self.com = np.array(
            [self.origin[0] + (jx.mean() + 0.5) * c, self.origin[1] + (jy.mean() + 0.5) * c, self.board_z + zc[jz].mean()]
        )

    def _unseen(self, R: np.ndarray, tip: np.ndarray, opening: np.ndarray, ok: np.ndarray) -> np.ndarray:
        out = np.zeros(len(R))
        if self.space is not None and ok.any():
            out[ok] = _finger_unseen(self.space, self.board_z + self.top, R[ok], tip[ok], opening[ok])
        return out

    @functools.cached_property
    def _own(self) -> "_Heights":
        return _Heights(self.height_map, self.origin, self.cell)

    @functools.cached_property
    def _others(self) -> "_Heights":
        """别的物体多高。"""
        cell, lo = 0.004, self.origin - 0.20
        H = np.zeros(tuple(np.ceil((np.array(self.height_map.shape) * self.cell + 0.40) / cell).astype(int)), dtype=np.float32)
        p = self.around.points if self.around is not None else np.zeros((0, 3))
        ij = np.floor((p[:, :2] - lo) / cell).astype(int)
        on = np.all((ij >= 0) & (ij < H.shape), axis=1)
        np.maximum.at(H, tuple(ij[on].T), (p[on, 2] - self.board_z).astype(np.float32))
        return _Heights(cv2.morphologyEx(H, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) if on.any() else H, lo, cell)

    def digs_in(self, R: np.ndarray, tip: np.ndarray, opening: np.ndarray) -> np.ndarray:
        """手指张这么开伸下去，会不会扎进旁边的东西里（把它们当实心的）。离边 4 mm、深 5 mm 以内的不算，留给后面细查。"""
        if self.around is None or not len(self.around.points):
            return np.zeros(len(R), dtype=bool)
        x, y, d = _finger_samples()
        local = np.stack([np.broadcast_to(v, (len(R), 2 * len(x))) for v in (np.r_[x, x], np.r_[y, -y], np.r_[-d, -d])], axis=-1)
        local = local + 0.5 * opening[:, None, None] * np.r_[np.ones(len(x)), -np.ones(len(x))][:, None] * [0.0, 1.0, 0.0]
        p = tip[:, None] + np.matmul(local, R.transpose(0, 2, 1))
        return (self._others.eroded(p[..., 0], p[..., 1]) > p[..., 2] - self.board_z + 0.005).any(1)

    def patch(self, R: np.ndarray, tip: np.ndarray) -> np.ndarray:
        """两指之间和周围的局部外形，给打分网络看：(N, 21, 33, 20) = 沿手指宽度 7 层 ×（在物体里面多深、离板面多高、在别的物体里面多深），开合方向 33 格，深度 20 格。"""
        x, y, d = np.meshgrid(PATCH_X, PATCH_Y, PATCH_D, indexing="ij")
        local = np.stack([x.ravel(), y.ravel(), -d.ravel()]).astype(np.float32)
        out = np.empty((len(R), 3, local.shape[1]), dtype=np.float32)
        for i in range(0, len(R), 128):
            x, y, z = R[i : i + 128].astype(np.float32).transpose(1, 0, 2) @ local + tip[i : i + 128].astype(np.float32).T[..., None]          # 各 (n, M)
            z -= self.board_z
            for k, h in ((0, self._own.solid(x, y)), (2, self._others.solid(x, y))):
                np.clip((h - z) / 0.008, -1.0, 1.0, out=out[i : i + 128, k])
            np.clip(z / 0.020, -1.0, 1.0, out=out[i : i + 128, 1])
        return out.reshape(len(R), 3 * len(PATCH_X), len(PATCH_Y), len(PATCH_D))

    def overview(self, R: np.ndarray, tip: np.ndarray) -> np.ndarray:
        """从上往下看周围一大块，给打分网络看：(N, 4, 28, 28) = （自己多高、别的物体多高、比指尖高多少、是不是木板），第一维垂直于开合方向，第二维顺着开合方向。"""
        y = R[:, :2, 1] / np.maximum(np.linalg.norm(R[:, :2, 1], axis=1, keepdims=True), 1e-6)
        x = np.column_stack([-y[:, 1], y[:, 0]])
        xy = tip[:, None, None, :2] + VIEW[None, :, None, None] * x[:, None, None] + VIEW[None, None, :, None] * y[:, None, None]
        xy = xy.astype(np.float32)
        own, other = self._own(xy[..., 0], xy[..., 1]), self._others(xy[..., 0], xy[..., 1])
        x0, x1, y0, y1 = self.around.board if self.around is not None else (-9.0, 9.0, -9.0, 9.0)
        on = (xy[..., 0] > x0) & (xy[..., 0] < x1) & (xy[..., 1] > y0) & (xy[..., 1] < y1)
        above = (np.maximum(own, other) - (tip[:, None, None, 2] - self.board_z)) / 0.03
        return np.clip(np.stack([own / 0.15, other / 0.15, above, np.where(on, 1.0, -1.0)], axis=1), -1.0, 1.0).astype(np.float32)

    def context(self, R: np.ndarray, tip: np.ndarray, opening: np.ndarray) -> np.ndarray:
        """局部外形看不到的整体信息 (N, 11)：张开多宽、重心在夹爪里的位置、物体多高多大、手指离板面多高、手往哪边斜、搬走时往手的哪个方向走，
        最后一项训练时用来区分两批数据（只是慢慢提起来的是 1），平时都是 0。"""
        com = np.einsum("nij,ni->nj", R, self.com[None] - tip)
        size = float(np.cbrt(max(1e-9, float(self.height_map.sum()) * self.cell**2)))
        x = np.column_stack([-R[:, 1, 1], R[:, 0, 1]])
        lean = (R[:, :2, 2] * x).sum(1)
        away = np.zeros((len(R), 2))
        if self.around is not None:            # 竹篮在右边：绕着底座顺时针转过去
            out = tip[:, :2] - self.around.base_xy
            away = np.column_stack([out[:, 1], -out[:, 0]]) / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)
        return np.column_stack([
            opening / 0.09, com / 0.04, np.full(len(R), self.top / 0.10), np.full(len(R), size / 0.05), (tip[:, 2] - self.board_z) / 0.05, lean, (away * x).sum(1), (away * R[:, :2, 1]).sum(1), np.zeros(len(R)),
        ]).astype(np.float32)

    # ------------------------------------------------------------------
    def evaluate(self, R: np.ndarray, tip: np.ndarray, *, opening: np.ndarray | None = None, recentre: bool = True) -> Evaluated:
        parts = [
            self._evaluate(R[i : i + 384], tip[i : i + 384], None if opening is None else opening[i : i + 384], recentre)
            for i in range(0, len(R), 384)
        ]
        return Evaluated(*(np.concatenate([getattr(p, f.name) for p in parts]) for f in dataclasses.fields(Evaluated)))

    def _evaluate(self, R: np.ndarray, tip: np.ndarray, opening: np.ndarray | None, recentre: bool) -> Evaluated:
        C, cell = len(R), self.cell
        Rf = R.astype(np.float32)
        mid0 = np.append(self.origin, self.board_z)                 # 先减掉一个附近的点，单精度才够准
        X, Y, D = Rf.transpose(2, 0, 1) @ (self.V - mid0).astype(np.float32).T - np.einsum("cij,ci->jc", R, tip - mid0).astype(np.float32)[..., None]          # 夹爪坐标，各 (C, N)
        np.negative(D, out=D)                                      # 离指尖平面多深
        ci, ni = np.nonzero((D > -0.002) & (D < 0.077) & (np.abs(X) < 0.030) & (np.abs(Y) < 0.100))
        x, y, d = X[ci, ni], Y[ci, ni], D[ci, ni]

        def extreme(f: np.ufunc, v: np.ndarray, on: np.ndarray, empty: float) -> np.ndarray:
            """每个抓法在 on 里的最大、最小值。ci 是排好序的。"""
            out, c = np.full(C, empty), ci[on]
            if len(c):
                first = np.flatnonzero(np.diff(c, prepend=-1))
                out[c[first]] = f.reduceat(v[on], first)
            return out

        hx, th = np.interp(d, _D, _HALF_X), np.interp(d, _D, _THICK_Y)

        # 1) 被两指跨住的那一段材料
        zone = (np.abs(x) <= hx - 0.0005) & (d >= -0.0002) & (d <= PALM_D)
        nb = 50
        b = np.clip(((y + 0.100) / _BIN).astype(int), 0, nb - 1)
        occ = np.bincount(ci[zone] * nb + b[zone], minlength=C * nb).reshape(C, nb) > 0
        empty2 = ~occ & ~np.pad(occ, ((0, 0), (0, 1)))[:, 1:]      # 连续两格空（>= 8mm）才算断开，手指才塞得进
        mid_b = nb // 2
        # 从中心往两边找第一处断开；中心格可能正好是空的，往两侧各放宽一格
        right = np.where(empty2[:, mid_b:].any(1), mid_b + empty2[:, mid_b:].argmax(1), nb)
        lg = (~occ & ~np.pad(occ, ((0, 0), (1, 0)))[:, :-1])[:, : mid_b][:, ::-1]
        left = np.where(lg.any(1), mid_b - lg.argmax(1), 0)
        y_r, y_l = right * _BIN - 0.100, left * _BIN - 0.100
        run = zone & (y >= y_l[ci]) & (y < y_r[ci])
        hi, lo = extreme(np.maximum, y, run, -np.inf), extreme(np.minimum, y, run, np.inf)
        ok = np.isfinite(hi) & np.isfinite(lo)
        hi, lo = np.where(ok, hi, 0.0), np.where(ok, lo, 0.0)
        width = hi - lo + cell
        mid = (hi + lo) / 2.0 if recentre else np.zeros(C)

        # 2) 张开宽度：每侧留 15mm，旁边有别的材料时收窄
        wide = (np.abs(x) <= hx + 0.002) & ~run & (d >= -0.001)
        nr, nl = extreme(np.minimum, y, wide & (y > hi[ci] + _BIN), np.inf), extreme(np.maximum, y, wide & (y < lo[ci] - _BIN), -np.inf)
        side_gap = np.minimum(nr - hi, lo - nl) - cell
        if opening is None:
            opening = np.minimum(np.minimum(width + 0.030, MAX_OPEN_M), width + 2.0 * (side_gap - 0.0115))
        half = opening / 2.0
        margin = np.minimum(half - (hi + cell / 2 - mid), half + (lo - cell / 2 - mid))
        ok &= (margin >= 0.0035) & (width <= MAX_WIDTH_M)

        # 3) 手指、掌面、腕部相机不能碰到物体
        ay = np.abs(y - mid[ci])
        hit = (np.abs(x) <= hx + 0.0015) & (d >= -0.0015) & (ay >= half[ci] - 0.0005) & (ay <= half[ci] + th + 0.0015)
        ok &= np.bincount(ci[hit], minlength=C) < 2
        cd, nd = np.nonzero(D > PALM_D - 0.004)                    # 比掌面还高的点，矮的物体一个也没有
        X, Y, cam = X[cd, nd], Y[cd, nd] - mid[cd].astype(np.float32), D[cd, nd] > CAMERA_D - 0.004
        few = lambda on: np.bincount(cd[on], minlength=C) < 2        # noqa: E731
        ok &= few((np.abs(Y) < 0.087) & (np.abs(X) < 0.040))
        cam_neg = few(cam & (X > -0.097) & (X < 0.034) & (Y > -0.041) & (Y < 0.056))
        cam_pos = few(cam & (X < 0.097) & (X > -0.034) & (Y < 0.041) & (Y > -0.056))
        ok &= cam_neg | cam_pos

        # 4) 两侧接触面：面积、中心、法向偏角
        sides = []
        hid = self.hidden[ni]
        for sgn, edge in ((1.0, hi), (-1.0, lo)):
            depth = sgn * (edge[ci] - y)                             # 离该侧最外沿多深
            p = run & (depth <= 0.0035)
            cp = ci[p]
            n = np.bincount(cp, minlength=C).astype(np.float64)
            nz_ = np.maximum(n, 1.0)
            xc = np.bincount(cp, x[p], minlength=C) / nz_
            dc = np.bincount(cp, d[p], minlength=C) / nz_
            vx = np.bincount(cp, (x[p] - xc[cp]) ** 2, minlength=C) / nz_
            vd = np.bincount(cp, (d[p] - dc[cp]) ** 2, minlength=C) / nz_
            hd = np.bincount(cp, hid[p], minlength=C) / nz_
            f = run & (depth <= 0.010)
            cf, xf, df, sf = ci[f], x[f] - xc[ci[f]], d[f] - dc[ci[f]], depth[f]
            S = lambda v: np.bincount(cf, v, minlength=C)            # noqa: E731, B023
            m = np.maximum(S(np.ones_like(xf)), 1.0)
            A = np.empty((C, 3, 3))
            A[:, 0, 0], A[:, 0, 1], A[:, 0, 2] = m, S(xf), S(df)
            A[:, 1, 1], A[:, 1, 2], A[:, 2, 2] = S(xf * xf) + m * 1.0e-5, S(xf * df), S(df * df) + m * 1.0e-5
            A[:, 1, 0], A[:, 2, 0], A[:, 2, 1] = A[:, 0, 1], A[:, 0, 2], A[:, 1, 2]
            sol = np.linalg.solve(A, np.stack([S(sf), S(xf * sf), S(df * sf)], axis=1)[..., None])[..., 0]
            sides.append((n * cell * self.dz * 1e6, xc, dc, sol[:, 1], sol[:, 2], np.sqrt(12 * vx), np.sqrt(12 * vd), hd))
        (a1, x1, d1, bx1, bd1, sx1, sd1, h1), (a2, x2, d2, bx2, bd2, sx2, sd2, h2) = sides
        com = np.einsum("ci,cij->cj", self.com[None] - tip, R)
        ex, ed = com[:, 0] - (x1 + x2) / 2.0, -com[:, 2] - (d1 + d2) / 2.0
        arm = ex[:, None] * R[:, :, 0] - ed[:, None] * R[:, :, 2]
        engage = np.maximum(extreme(np.maximum, d, run, 0.0), 0.0)
        deg = lambda t: np.degrees(np.arctan(t))                     # noqa: E731
        # slope_d > 0：越靠近指尖越宽，往上提会滑脱；< 0 是上宽下窄，反而兜得住
        worst_d = np.where(np.abs(bd1) > np.abs(bd2), bd1, bd2)
        worst_d = np.where(np.maximum(bd1, bd2) > 0, np.maximum(bd1, bd2), worst_d)
        in_slab = run & (np.abs(x) <= 0.013) & (d <= 0.030)
        fill = np.bincount(ci[in_slab], minlength=C) / np.maximum(np.bincount(ci[run], minlength=C), 1)
        area = np.minimum(a1, a2)
        feat = np.column_stack(
            [
                deg(np.maximum(np.abs(bx1), np.abs(bx2))), deg(worst_d),
                np.degrees(np.arctan2(np.abs(x1 - x2), width + 0.004)), np.degrees(np.arctan2(np.abs(d1 - d2), width + 0.004)),
                area, 1000 * np.hypot(arm[:, 0], arm[:, 1]), 1000 * width, 1000 * margin, 1000 * np.minimum(d1, d2),
                1000 * np.maximum(np.abs(x1), np.abs(x2)), 1000 * np.minimum(sx1, sx2), 1000 * np.minimum(sd1, sd2), 1000 * engage,
                np.degrees(np.arccos(np.clip(-R[:, 2, 2], -1, 1))), 1000 * (tip[:, 2] - self.board_z), np.full(C, 1000 * self.top),
                np.maximum(h1, h2), fill, self._unseen(R, tip + mid[:, None] * R[:, :, 1], opening, ok),
            ]
        )
        ok &= (area > 4.0) & (feat[:, 0] < 40) & (feat[:, 1] < 40) & (feat[:, 2] < 40) & (feat[:, 3] < 40) & (feat[:, 16] < 0.25)
        score = quality(feat)
        return Evaluated(
            ok=ok,
            score=np.where(ok, score, 0.0),
            tip=tip + mid[:, None] * R[:, :, 1],
            width=width,
            opening=opening,
            angle_deg=np.maximum.reduce([feat[:, 0], np.abs(feat[:, 1]), feat[:, 2], feat[:, 3]]),
            camera_ok=np.column_stack([cam_neg, cam_pos]),
            feat=feat,
        )


@functools.cache
def _quality_model() -> dict:
    return json.loads(Path(__file__).with_name("grasp_quality.json").read_text(encoding="utf-8"))


def _finger_samples() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.repeat([0.002, 0.012, 0.024, 0.038, 0.052], 3)
    return np.tile([-0.6, 0.0, 0.6], 5) * np.interp(d, _D, _HALF_X), np.interp(d, _D, _THICK_Y) / 2.0, d


def quality(feat: np.ndarray) -> np.ndarray:
    """粗略的成功率 0~1，用来从上千个候选里先挑出几百个：每个特征一条分段线性曲线，相加后过 sigmoid（曲线由物理仿真试验拟合）。"""
    model = _quality_model()
    logit = np.full(len(feat), float(model["intercept"]))
    for name, curve in model["curves"].items():
        logit += np.interp(feat[:, FEATURES.index(name)], curve["x"], curve["y"])
    return 1.0 / (1.0 + np.exp(-logit))


def _axis_rot(axis: np.ndarray, rad: float) -> np.ndarray:
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(rad) * k + (1 - np.cos(rad)) * k @ k


class GraspSampler:
    """枚举并排序抓取。kin 用来提前去掉手臂够不到的朝向。"""

    TILTS_DEG = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0, 60.0, -60.0)
    DEPTHS_M = (0.012, 0.022, 0.034, 0.048, 0.060)

    def __init__(self, cfg: BenchConfig, kin: PiperKinematics | None = None) -> None:
        self.cfg = cfg
        self.kin = kin
        self.board_z = 0.0

    def clearance(self, top_m: float) -> float:
        """手指最低点离板面的距离：普通物体 3 mm；矮的要更低，扁平的轻轻贴住板面，否则高度差 1~2 mm 就从上面滑过去了。"""
        return float(np.interp(top_m, [0.005, 0.015, 0.025], [-0.001, 0.0015, 0.003]))

    def reach(self, R: np.ndarray, tip: np.ndarray) -> np.ndarray:
        """(N, 2) 手臂做不做得到：抓取点、沿手指方向退出、直着抬起都够得着，手腕也不用翻。两列对应腕部相机的两个朝向。"""
        out = np.ones((len(R), 2), dtype=bool)
        if self.kin is None or not len(R):
            return out
        A = self.cfg.T_left_board
        for j, s in enumerate((1.0, -1.0)):
            T = np.tile(np.eye(4), (len(R), 1, 1))
            T[:, :3, :3] = A[:3, :3] @ R @ np.diag([s, s, 1.0])
            T[:, :3, 3] = apply(A, tip) - TIP_Z_M * T[:, :3, 2]
            q, ok = self.kin.ik_batch(T, np.tile(self.cfg.left_arm.look, (len(R), 1)))
            for step in (-0.050 * T[:, :3, 2], 0.065 * A[:3, 2]):
                T2 = T.copy()
                T2[:, :3, 3] += step
                q2, ok2 = self.kin.ik_batch(T2, q)
                ok = ok & ok2 & (np.abs(q2 - q).max(1) < 1.0)
            out[:, j] = ok
        return out

    def orientations(self, solid: ObjectSolid) -> list[np.ndarray]:
        occ = np.argwhere(solid.height_map > 0).astype(np.float64)
        yaws = list(np.radians(np.arange(0.0, 180.0, 15.0)))
        if len(occ) > 5:
            _, vec = np.linalg.eigh(np.cov((occ - occ.mean(0)).T))
            for v in vec.T:     # 物体自身的主轴方向也要试，不受 15° 间隔限制
                a = float(np.arctan2(v[1], v[0])) % np.pi
                yaws = [y for y in yaws if abs((y - a + np.pi / 2) % np.pi - np.pi / 2) > np.radians(4)] + [a]
        R = []
        for yaw in yaws:
            close = np.array([np.cos(yaw), np.sin(yaw), 0.0])
            for tilt in self.TILTS_DEG:
                app = _axis_rot(close, np.radians(tilt)) @ np.array([0.0, 0.0, -1.0])
                R.append(np.column_stack([np.cross(close, app), close, app]))
        R = np.array(R)
        # 高物体的上部往往够不着，下半截却可以：几个高度里有一个行就留下，每个候选自己够不够得着在 rank 里再查
        ok = np.zeros(len(R), dtype=bool)
        for z in (solid.top - 0.035, 0.5 * solid.top, 0.015):
            ok |= self.reach(R, np.tile([solid.com[0], solid.com[1], self.board_z + max(z, 0.006)], (len(R), 1))).any(1)
        return list(R[ok])

    def sample(self, solid: ObjectSolid) -> tuple[np.ndarray, np.ndarray]:
        """返回 (R, tip)：每个朝向下，每个切面里能被跨住的材料段。"""
        Rs, tips, widths = [], [], []
        clear = self.clearance(solid.top)
        c = solid.cell
        for R in self.orientations(solid):
            Q = solid.V @ R.astype(np.float32)
            x, y, z = Q[:, 0], Q[:, 1], Q[:, 2]
            x_com = float(solid.com @ R[:, 0])
            lo, hi = float(x.min()), float(x.max())
            step = max(0.007, (hi - lo) / 18.0)
            xs = np.unique(np.concatenate([np.arange(x_com, lo - 1e-6, -step), np.arange(x_com, hi + 1e-6, step)]))
            for x0 in xs:
                s = np.abs(x - x0) <= 0.013
                if s.sum() < 3:
                    continue
                ys, zs = y[s], z[s]
                top = float(zs.min())
                # 手指最低点不低于板面 + 余量
                floor = (R[2, 0] * x0 - abs(R[2, 0]) * _HALF_X[0] - self.board_z - clear) / -R[2, 2]
                seen = set()
                for e in self.DEPTHS_M:
                    tz = min(floor, top + e)
                    key = round(tz, 4)
                    if key in seen or tz < top + 0.0008:
                        continue
                    seen.add(key)
                    yy = np.sort(ys[(zs <= tz) & (zs >= tz - PALM_D)])
                    if len(yy) < 2:
                        continue
                    cut = np.flatnonzero(np.diff(yy) > 0.0085)
                    for a, b in zip(np.r_[0, cut + 1], np.r_[cut, len(yy) - 1]):
                        w = float(yy[b] - yy[a]) + c
                        if w <= MAX_WIDTH_M:
                            Rs.append(R)
                            tips.append(R @ np.array([x0, (yy[a] + yy[b]) / 2.0, tz]))
                            widths.append(w)
        if not Rs:
            return np.zeros((0, 3, 3)), np.zeros((0, 3))
        Rs, tips = np.asarray(Rs), np.asarray(tips)
        free = ~solid.digs_in(Rs, tips, np.asarray(widths) + 2.0 * SIDES_M[-1])          # 贴着物体伸下去都会扎进旁边的东西里，就不用细算了
        return Rs[free], tips[free]

    def robust_score(self, solid: ObjectSolid, R: np.ndarray, ev: Evaluated, n: int = 10) -> np.ndarray:
        """给位姿加上标定级别的误差（约 ±4mm、±4°）再评估，取平均：在边缘上勉强成立的抓取会被压下去。"""
        rng = np.random.default_rng(0)
        total = ev.score.copy()
        for _ in range(n):
            dp = rng.normal(0.0, [0.0035, 0.0035, 0.0015], size=(len(R), 3))
            ang = rng.normal(0.0, np.radians(3.0), size=len(R))
            ca, sa = np.cos(ang), np.sin(ang)
            Z = np.zeros((len(R), 3, 3))
            Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1], Z[:, 2, 2] = ca, -sa, sa, ca, 1.0
            r = solid.evaluate(Z @ R, ev.tip + dp, opening=ev.opening, recentre=False)
            total += r.score
        return total / (n + 1)

    def fit_between(self, solid: ObjectSolid, R: np.ndarray, ev: Evaluated, others: Cloud) -> tuple[Evaluated, np.ndarray]:
        """旁边有别的东西时：手指张到两边都塞得下的大小，手掌、相机会碰到的去掉。返回 (评估结果, 离旁边的东西多远 (N,))。"""
        room = np.full(len(R), FINGER_OBSTACLE_GAP_M)
        idx = np.flatnonzero(ev.ok & ev.camera_ok.any(1))
        if others.tree is None or not len(idx):
            return ev, room
        rot, tip = R[idx], ev.tip[idx]
        origin = tip - TIP_Z_M * rot[:, :, 2]
        # 每侧留多宽：留得越多越不怕偏，但离旁边的东西就越近
        side_max, best = (ev.opening[idx] - ev.width[idx]) / 2.0, np.full(len(idx), -2.0)
        opening, free = ev.opening[idx].copy(), np.zeros(len(idx))
        ask = np.arange(len(idx))
        for side in SIDES_M:
            use = np.minimum(side_max[ask], side)
            wide = ev.width[idx[ask]] + 2.0 * use
            gap = others.near(hand_points(rot[ask], origin[ask], "fingers", wide), FINGER_OBSTACLE_GAP_M, TIGHT_FINGER_M)
            gap[solid.digs_in(rot[ask], tip[ask], wide)] = 0.0
            worth = np.where(gap >= TIGHT_FINGER_M, gap + np.minimum(use, 0.008), gap - 1.0)           # 塞得下的才比哪个更宽裕
            better = worth > best[ask] + 1e-4
            j = ask[better]
            best[j], opening[j], free[j] = worth[better], wide[better], gap[better]
            ask = ask[gap < FINGER_OBSTACLE_GAP_M]
            if not len(ask):
                break
        room[idx] = np.minimum(free, FINGER_OBSTACLE_GAP_M)
        ok = free >= TIGHT_FINGER_M
        cam = ev.camera_ok.copy()
        for j, name in enumerate(("camera_neg", "camera_pos")):
            gap = np.full(len(idx), 0.0)
            gap[ok] = others.near(hand_points(rot[ok], origin[ok], name), TIGHT_BODY_M, TIGHT_BODY_M)
            cam[idx, j] &= gap >= TIGHT_BODY_M
        ev = dataclasses.replace(ev, camera_ok=cam)
        ev.ok[idx[~ok]] = False
        moved = idx[ok & (opening < ev.opening[idx] - 1e-6)]
        if len(moved):
            new = np.zeros(len(R))
            new[idx] = opening
            again = solid.evaluate(R[moved], ev.tip[moved], opening=new[moved], recentre=False)
            for f in ("score", "opening", "feat"):
                getattr(ev, f)[moved] = getattr(again, f)
            ev.ok[moved] &= again.ok
        return ev, room

    def feasible(self, solid: ObjectSolid, R: np.ndarray, tip: np.ndarray, others: Cloud | None = None) -> tuple[Evaluated, np.ndarray]:
        """评估，够不着的、会碰到旁边东西的都标成不行。返回 (评估结果, 手指离旁边的东西多远)。others: 旁边的东西（木板坐标系）。"""
        ev = solid.evaluate(R, tip)
        ev.camera_ok &= self.reach(R, ev.tip)
        return self.fit_between(solid, R, ev, others) if others is not None else (ev, np.full(len(R), FINGER_OBSTACLE_GAP_M))

    def rank(self, solid: ObjectSolid, R: np.ndarray, tip: np.ndarray, keep: int, others: Cloud | None = None) -> tuple[np.ndarray, Evaluated, np.ndarray]:
        """评估 → 去掉会碰到旁边东西的 → 粗选 → 网络打分 → 去重。others: 旁边的东西（木板坐标系）。

        返回 (R, 评估结果, (N, 3) 夹住搬走、碰动别的、有东西掉下木板的概率)，从好到坏。
        """
        return self.best(solid, R, *self.feasible(solid, R, tip, others), keep)

    def best(self, solid: ObjectSolid, R: np.ndarray, ev: Evaluated, room: np.ndarray, keep: int) -> tuple[np.ndarray, Evaluated, np.ndarray]:
        """从 feasible 的结果里挑出最好的，见 rank。"""
        # 粗选：离旁边的东西很近时，偏一点就会碰到，打折
        crowd = np.interp(room, [TIGHT_FINGER_M, FINGER_OBSTACLE_GAP_M], [0.8, 1.0])
        pick = np.flatnonzero(ev.ok & ev.camera_ok.any(1))
        pick = pick[np.argsort(-ev.score[pick] * crowd[pick])][:500]
        sub = Evaluated(*(getattr(ev, f.name)[pick] for f in dataclasses.fields(Evaluated)))
        Rk = R[pick]
        if not len(pick):
            return Rk, sub, np.zeros((0, 3))
        net = grasp_net()
        if net is None:         # 没有训练好的网络时用公式
            odds = np.column_stack([self.robust_score(solid, Rk, sub) * crowd[pick], np.zeros(len(pick)), np.zeros(len(pick))])
        else:
            odds = net(solid.patch(Rk, sub.tip), solid.overview(Rk, sub.tip), solid.context(Rk, sub.tip, sub.opening), sub.feat)
        chosen: list[int] = []
        for i in np.argsort(-worth(*odds.T)):
            if len(chosen) >= keep:
                break
            if odds[i, 0] <= 0.05:
                continue
            if chosen:
                j = np.asarray(chosen)
                close = (
                    (np.linalg.norm(sub.tip[j] - sub.tip[i], axis=1) < 0.010)
                    & (np.abs((Rk[j, :, 1] * Rk[i, :, 1]).sum(1)) > 0.985)
                    & ((Rk[j, :, 2] * Rk[i, :, 2]).sum(1) > 0.975)
                )
                if close.any():
                    continue
            chosen.append(int(i))
        k = np.asarray(chosen, dtype=int)
        return Rk[k], Evaluated(*(getattr(sub, f.name)[k] for f in dataclasses.fields(Evaluated))), odds[k]


__all__ = ["Evaluated", "GraspSampler", "MAX_OPEN_M", "ObjectSolid", "PALM_D", "TCP_Z_M", "finger_lowest_z"]

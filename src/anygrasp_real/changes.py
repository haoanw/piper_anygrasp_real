"""两张照片之间哪里变了。

松手时拍一张，和认物体的那张比，确认刚抓的已经不在、下一个还在原处，就不用重新认一遍；伸下去之前再比一次，免得东西被人挪走了还照旧往下抓。
只用 cam_high。相机不动，所以同一个像素看的是同一条视线。比两样东西：高度（深度相机），和去掉明暗起伏以后的图案（手臂的影子会让木板变暗）。
"""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np

from .cameras import CameraView
from .segment import BoardFit

SAME_PX = 1.2              # 图案挪动不到这么多像素，就算没动过（1 像素约 1 mm）
MAX_MOVED_M = 0.012        # 挪了不到这么多，抓的时候跟着挪；再多就重新认
SAME_SCORE = 0.60          # 图案的相似程度（1 是一模一样）到这么高，才算认出它还是原来那个
NEW_M, NEW_PX = 0.012, 80  # 比原来高出这么多、连成这么大一片，就是多出了东西
BIG_M, BIG_PX = 0.030, 600 # 更高更大的一片：人手伸进来了，或者有东西倒了
OUT_PX = 40                 # 连到木板外面这么远，就不是木板上的东西
WIDE_PX = 21               # 手臂上的线缆比这细，人的手和胳膊比这粗
ARM_DOTS_M = 0.014         # 手臂表面的点大约隔这么远
GONE_SCORE = 0.20          # 原来的地方图案只剩这么像（真机：没动过的都在 0.31 以上，动过的都在 0.07 以下）
HERE_SCORE = 0.50          # 原来的地方图案还有这么像，就不去旁边找了
SURE_SCORE = 0.70          # 图案有这么像，高度说它不在了也不信：反光的东西深度会乱跳
FOLLOW_SCORE, FOLLOW_PX = 0.85, 9.0      # 旁边不远处图案又对上了，而且对得这么好：跟着挪过去抓
FLAT_M = 0.012             # 比这矮的，深度相机分不清还在不在，只看图案
REACH_PX = 14              # 往四周找多远
SAME_COLOR = 12.0          # 颜色只差这么一点，说不准换没换东西


@dataclasses.dataclass
class Moved:
    """一个物体在后来那张照片里的情况。"""

    seen: float                # 看得见的比例
    score: float               # 挪到最像的地方时，图案有多像
    shift_px: np.ndarray       # (2,) 挪了多少像素
    height_change_m: float     # 高度变了多少（负的是变矮了）
    odd: float                 # 高度对不上的地方占多大比例
    still: float = 1.0         # 就在原来的地方比，图案有多像

    @property
    def same(self) -> bool:
        """看得见的部分没动过。"""
        return self.score > SAME_SCORE and abs(self.height_change_m) < 0.006 and self.odd < 0.25


def _pattern(gray: np.ndarray) -> np.ndarray:
    """去掉慢慢变化的明暗，只留图案。"""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    base = cv2.GaussianBlur(g, (0, 0), 9.0)
    return (g - base) / (base + 20.0)


def _grow(m: np.ndarray, px: int) -> np.ndarray:
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))) > 0


def arm_pixels(view: CameraView, cloud: np.ndarray) -> np.ndarray:
    """手臂（点云 cloud，和 view 的相机位姿在同一个坐标系里）挡住的像素。"""
    (H, W), pad = view.depth_m.shape, 40
    z = (cloud - view.T_left_cam[:3, 3]) @ view.T_left_cam[:3, 2]
    p, z = cloud[z > 0.05], z[z > 0.05]
    uv = np.round(view.project(p)).astype(np.int32) + pad
    inside = (uv[:, 0] >= 0) & (uv[:, 0] < W + 2 * pad) & (uv[:, 1] >= 0) & (uv[:, 1] < H + 2 * pad)
    m = np.zeros((H + 2 * pad, W + 2 * pad), np.uint8)
    for near, far in ((0.05, 0.22), (0.22, 0.32), (0.32, 0.50), (0.50, 9.0)):       # 离相机越近，点和点之间在画面上隔得越开
        at, one = uv[inside & (z >= near) & (z < far)], np.zeros_like(m)
        one[at[:, 1], at[:, 0]] = 1
        gap = max(13, int(view.fx * ARM_DOTS_M / max(near, 0.15))) | 1
        m |= cv2.morphologyEx(one, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))
    return cv2.dilate(m[pad:-pad, pad:-pad], np.ones((9, 9), np.uint8)) > 0


def slid(view: CameraView, mask: np.ndarray, height_m: float, px: np.ndarray) -> np.ndarray:
    """占着 mask、高 height_m 的物体在图上挪了 px 像素，是水平方向的多少米（view 的相机位姿在哪个坐标系，就是哪个坐标系，板面是 z = 0）。"""
    def at(u: float, v: float) -> np.ndarray:
        ray = view.T_left_cam[:3, :3] @ [(u - view.cx) / view.fx, (v - view.cy) / view.fy, 1.0]
        o = view.T_left_cam[:3, 3]
        return o + ray * (height_m - o[2]) / ray[2]

    ys, xs = np.nonzero(mask)
    c = np.array([xs.mean(), ys.mean()])
    return at(*(c + px)) - at(*c)


def unmoving(rise: np.ndarray, before: np.ndarray | None, zone: np.ndarray) -> bool:
    """多出来的又高又大的那一片，和上一眼比动没动。人的手不会一动不动；动都不动的，是放在那里的东西。rise、before: 两眼里比原来高出多少。"""
    if before is None:
        return False
    now, was = np.nan_to_num(rise), np.nan_to_num(before)
    tall = ((now > BIG_M) | (was > BIG_M)) & zone
    return bool(tall.any()) and float((np.abs(now - was)[tall] > 0.02).mean()) < 0.05


def _patches(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(每个像素属于第几片, 每片有多少像素)，第 0 片是空的。先去掉细条：物体边缘的深度本来就会晃。"""
    _, label, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)))
    size = stats[:, cv2.CC_STAT_AREA]
    size[0] = 0
    return label, size


def _biggest(m: np.ndarray) -> int:
    """最大的一片有多少像素。"""
    return int(_patches(m)[1].max())


def big_enough(m: np.ndarray, px: int) -> np.ndarray:
    """只留下不少于 px 个像素的片。"""
    label, size = _patches(m)
    return (size >= px)[label]


def _joined_to(arm: np.ndarray, m: np.ndarray, through: np.ndarray) -> np.ndarray:
    """m 里经过 through 能和手臂连上的部分。"""
    label = cv2.connectedComponents((arm | through).astype(np.uint8))[1]
    mine = np.unique(label[arm])
    return m & np.isin(label, mine[mine > 0])


class Before:
    """认物体的那张照片。"""

    def __init__(self, view: CameraView, fit: BoardFit, hidden: np.ndarray) -> None:
        """view 的相机位姿在木板坐标系里；hidden: 当时被手臂挡住的像素。"""
        H, W = view.depth_m.shape
        v, u = np.mgrid[0:H, 0:W]
        n, R, o = np.array([-fit.a, -fit.b, 1.0]), view.T_left_cam[:3, :3], view.T_left_cam[:3, 3]
        k = n @ R
        self._per_m = (k[0] * (u - view.cx) / view.fx + k[1] * (v - view.cy) / view.fy + k[2]).astype(np.float32)      # 深度每多 1 米，离板面的高度变多少
        self._at_0 = float(n @ o - fit.c)
        self.view, self.hidden = view, hidden
        self.height, self.pattern = self._height(view), _pattern(cv2.cvtColor(view.rgb_bgr, cv2.COLOR_BGR2GRAY))

    def _height(self, view: CameraView) -> np.ndarray:
        h = view.depth_m * self._per_m + self._at_0
        ok = np.isfinite(h)
        return np.where(ok, cv2.medianBlur(np.where(ok, h, 0.0).astype(np.float32), 5), np.nan)

    def after(self, view: CameraView, arm: np.ndarray) -> "After":
        """后来拍的一张。arm: 这张里被手臂挡住的像素。"""
        return After(self, view, arm)


class After:
    def __init__(self, before: Before, view: CameraView, arm: np.ndarray) -> None:
        self.before, self.view, self.height = before, view, before._height(view)
        self.pattern = _pattern(cv2.cvtColor(view.rgb_bgr, cv2.COLOR_BGR2GRAY))
        self.rise = self.height - before.height
        # 和手臂连着的、一下子近了很多的地方，也是手臂（边缘的拖影、线缆）。手臂旁边的深度会缺一块，线缆常常隔着这一块
        near, high = (self.rise > 0.05) & ~arm, (self.rise > 0.02) & ~arm
        lost = np.isnan(self.height) & np.isfinite(before.height) & ~arm
        thin = high & (cv2.morphologyEx(high.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (WIDE_PX, WIDE_PX))) == 0)
        self.hidden = _grow(arm | _joined_to(arm, near, near) | _joined_to(arm, thin, thin | lost), 4) | before.hidden

    def still_at(self, mask: np.ndarray, others: np.ndarray) -> bool:
        """只看图案和颜色，mask 里原来的东西是不是还在（薄得看高度分不清，或者那里没有深度时用）。"""
        look = self.look(mask, others)
        if look.score > 0.5 and float(np.hypot(*look.shift_px)) < 4:
            return True
        core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        at = core & ~self.hidden if (core & ~self.hidden).any() else mask
        return float(np.linalg.norm(np.median(self.view.rgb_bgr[at], axis=0) - np.median(self.before.view.rgb_bgr[at], axis=0))) < SAME_COLOR

    def look(self, mask: np.ndarray, others: np.ndarray) -> Moved:
        """before 里占着 mask 这些像素的物体，现在怎么样了。others: 别的物体（包括刚拿走的）占的像素，不拿来比。"""
        core, free = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, ~self.hidden & ~(others & ~mask)
        zone = _grow(mask, 5) & free
        seen = float((core & ~self.hidden).sum() / max(core.sum(), 1))
        if (core & free).sum() < 60:
            return Moved(seen, 0.0, np.zeros(2), np.nan, 1.0)
        shift, score, still = self._shift(zone)
        dx, dy = np.round(shift).astype(int)
        ys, xs = np.nonzero(core & free)
        y, x = np.clip(ys + dy, 0, mask.shape[0] - 1), np.clip(xs + dx, 0, mask.shape[1] - 1)
        d = self.height[y, x] - self.before.height[ys, xs]
        d = d[np.isfinite(d) & ~self.hidden[y, x]]
        if len(d) < 40:            # 透明、反光，两张里都没有深度：只看图案
            return Moved(seen, score, shift, 0.0, 0.0, still)
        return Moved(seen, score, shift, float(np.median(d)), float((np.abs(d) > 0.010).mean()), still)

    def where(self, mask: np.ndarray, others: np.ndarray, height_m: float) -> tuple[str, np.ndarray]:
        """before 里占着 mask 这些像素、高 height_m 的物体还在不在原处。

        返回 here 在 | hidden 被挡着，看不出来 | gone 不在了 | moved 挪了一点，后面是挪了多少像素。
        """
        m, see = self.look(mask, others), mask & ~self.hidden & ~(others & ~mask)
        if m.seen < 0.15 or see.sum() < 100:
            return "hidden", np.zeros(2)
        if m.still <= HERE_SCORE and m.score > FOLLOW_SCORE and float(np.hypot(*m.shift_px)) < FOLLOW_PX:
            return "moved", m.shift_px
        now, was = self.height[see], self.before.height[see]
        ok = np.isfinite(now) & np.isfinite(was)
        now, was = now[ok], was[ok]
        # 高的东西不在了，那里就变成板面那么高。只露出一小块时图案会碰巧有点像，所以先看高度
        low = float((now < np.maximum(0.006, 0.35 * was)).mean()) if height_m >= FLAT_M and len(now) > 30 else 0.0
        if low > 0.35 and m.still <= GONE_SCORE or low > 0.80 and m.still < SURE_SCORE:
            return "gone", np.zeros(2)
        if height_m >= FLAT_M or m.still > GONE_SCORE:
            return "here", np.zeros(2)
        front = len(now) > 0 and float((now > was + NEW_M).mean()) > 0.3         # 薄的只能看图案：图案变了，也可能是手指这样的东西挡在前面
        return "hidden" if front or m.seen < 0.5 else "gone", np.zeros(2)

    def _shift(self, zone: np.ndarray) -> tuple[np.ndarray, float, float]:
        """zone 里的图案挪了多少像素，返回 (挪动量, 相似程度, 不挪的相似程度)。先隔一个像素粗找，再细找。"""
        H, W = zone.shape
        ys, xs = np.nonzero(zone)
        a = self.before.pattern[ys, xs]

        def like(dx: int, dy: int, step: int) -> float:
            y, x = ys[::step] + dy, xs[::step] + dx
            ok = (y >= 0) & (y < H) & (x >= 0) & (x < W)
            ok[ok] = ~self.hidden[y[ok], x[ok]]
            if ok.sum() < 0.5 * len(ok):
                return -1.0
            p, q = a[::step][ok], self.pattern[y[ok], x[ok]]
            p, q = p - p.mean(), q - q.mean()
            return float((p * q).sum() / max(np.sqrt((p * p).sum() * (q * q).sum()), 1e-9))

        got = {(0, 0): like(0, 0, 1)}
        if got[0, 0] < 0.97:
            step = max(1, len(ys) // 1500)
            rough = {(dx, dy): like(dx, dy, step) for dx in range(-REACH_PX, REACH_PX + 1, 2) for dy in range(-REACH_PX, REACH_PX + 1, 2)}
            cx, cy = max(rough, key=rough.get)
            for bx, by in ((cx, cy), (0, 0)):
                for dx in (-2, -1, 0, 1, 2):
                    for dy in (-2, -1, 0, 1, 2):
                        if (bx + dx, by + dy) not in got:
                            got[bx + dx, by + dy] = like(bx + dx, by + dy, 1)
        else:
            got |= {(dx, dy): like(dx, dy, 1) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)}
        x, y = max(got, key=lambda k: got[k] - 0.002 * np.hypot(*k))
        best = got[x, y]
        # 抛物线插值到不足一个像素
        fine = []
        for (x0, y0), (x1, y1) in (((x - 1, y), (x + 1, y)), ((x, y - 1), (x, y + 1))):
            lo, hi = got.get((x0, y0)), got.get((x1, y1))
            bend = 0.0 if lo is None or hi is None else lo + hi - 2.0 * best
            fine.append(float(np.clip(0.5 * (lo - hi) / bend, -0.5, 0.5)) if bend < -1e-6 else 0.0)
        return np.array([x + fine[0], y + fine[1]]), best, got[0, 0]

    def reached_into(self, zone: np.ndarray, wide_px: int = 0) -> bool:
        """有没有一大片高的东西，从画面边上或者 zone 外面老远一直连到 zone 里：人的手和胳膊。倒在木板上的物体不会这样。

        wide_px: 比这细的不算。手臂伸在木板上方的时候，它的线缆也会横在画面里。
        """
        big = (np.nan_to_num(self.rise, nan=0.0) > BIG_M) & ~self.hidden
        if wide_px:
            big = cv2.morphologyEx(big.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wide_px, wide_px))) > 0
        n, label = cv2.connectedComponents(cv2.morphologyEx(big.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
        out = cv2.distanceTransform((~zone).astype(np.uint8), cv2.DIST_L2, 3) > OUT_PX
        out[:4] = out[-4:] = out[:, :4] = out[:, -4:] = True
        inside, outside = (np.bincount(label[m], minlength=n) for m in (zone & big, out & big))
        return bool(((inside > BIG_PX) & (outside > 60))[1:].any())

    def new_things(self, zone: np.ndarray, rise_m: float = NEW_M) -> int:
        """zone 里比原来高出 rise_m 的地方，最大的一片有多少像素。"""
        return _biggest(np.nan_to_num(self.rise, nan=0.0) * (zone & ~self.hidden) > rise_m)

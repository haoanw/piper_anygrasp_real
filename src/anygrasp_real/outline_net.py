"""从 SAM 的候选轮廓里挑出一个个物体：给每个轮廓打分（它是不是正好一个完整的物体），再挑出互不重叠、总分最高的一组。

SAM 几乎总能给出对的轮廓，但同时也给出零件和挨在一起的一堆，难的是挑。打分网络用仿真照片训练（tools/train_outlines.py）：
东西紧挨着、倒成一堆、互相压着，正确答案是知道的。权重在 outline_net.npz，只用 numpy，几毫秒算完。
"""

from __future__ import annotations

import functools
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).with_name("outline_net.npz")
POINT_PX = 121 / 4                  # 一个提示点管多大一块（隔一个像素取一个以后）


def _density(votes: np.ndarray, area: np.ndarray) -> np.ndarray:
    """轮廓里有多大比例的提示点把它当答案 (N, 3)：第一、二、三个答案。"""
    return np.minimum(votes / np.maximum(area / POINT_PX, 1.0)[:, None], 1.5)


def apart(mask: np.ndarray, bridge: np.ndarray) -> float:
    """轮廓散成几片时，第二大的那片占多少（0 是连成一片）。bridge: 隔在中间也算连着的地方，比如压在它上面的东西。"""
    v, u = np.nonzero(mask)
    box = (slice(max(0, v.min() - 3), v.max() + 4), slice(max(0, u.min() - 3), u.max() + 4))
    _, lab = cv2.connectedComponents(cv2.dilate((mask | bridge)[box].astype(np.uint8), np.ones((5, 5), np.uint8)))
    size = np.sort(np.bincount(lab[mask[box]]))
    return float(size[-2] / len(v)) if len(size) > 1 else 0.0


def describe(masks: np.ndarray, score: np.ndarray, stable: np.ndarray, votes: np.ndarray, height: np.ndarray, lab: np.ndarray, blocked: np.ndarray, board: np.ndarray, wood: np.ndarray) -> np.ndarray:
    """每个候选轮廓的特征 (N, F)：SAM 的意见、形状、边界两侧的高度差和颜色差、和别的轮廓怎么套着、里面有没有台阶。

    masks: (N, H, W)；height: 高出板面的米数，量不到的是 NaN；lab: 颜色；board: 木板的范围；wood: 木板的颜色。
    """
    v, u = np.nonzero(masks.any(0))
    y0, x0 = max(0, v.min() - 20) // 2 * 2, max(0, u.min() - 20) // 2 * 2
    box = (slice(y0, v.max() + 21, 2), slice(x0, u.max() + 21, 2))
    edge_of_photo = np.zeros(height.shape, dtype=bool)
    edge_of_photo[:3] = edge_of_photo[-3:] = edge_of_photo[:, :3] = edge_of_photo[:, -3:] = True
    M, H, L, wall, board = masks[(slice(None), *box)], height[box], lab[box].astype(np.float32), (blocked | edge_of_photo)[box], board[box]
    known = np.isfinite(H) & ~blocked[box]
    Z = np.where(known, np.clip(H, -0.02, 0.25), 0.0).astype(np.float32)
    n, w = len(M), M.shape[2]
    flat = M.reshape(n, -1).astype(np.float32)
    area = np.maximum(flat.sum(1), 1.0)
    inter = flat @ flat.T
    inside = inter / area[:, None]                    # inside[i, j]：i 有多少在 j 里面
    dens = _density(votes, area)
    rows, edges, cores = [], [], []
    three, five = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
    for i in range(n):
        vv, uu = np.nonzero(M[i])
        a, b, c, d = max(0, vv.min() - 9), vv.max() + 10, max(0, uu.min() - 9), uu.max() + 10
        m = M[i, a:b, c:d]
        m8 = m.astype(np.uint8)
        z, k, col = Z[a:b, c:d], known[a:b, c:d], L[a:b, c:d]
        blur = lambda x: cv2.GaussianBlur(x, (0, 0), 3.0, borderType=cv2.BORDER_CONSTANT)          # noqa: E731
        w_in, w_out = blur((m & k).astype(np.float32)), blur((~m & k).astype(np.float32))
        z_in, z_out = blur(z * (m & k)) / np.maximum(w_in, 1e-3), blur(z * (~m & k)) / np.maximum(w_out, 1e-3)
        c_in = cv2.blur(col * m[..., None], (5, 5)) / np.maximum(cv2.blur(m8.astype(np.float32), (5, 5)), 1e-3)[..., None]
        c_out = cv2.blur(col * ~m[..., None], (5, 5)) / np.maximum(cv2.blur((~m).astype(np.float32), (5, 5)), 1e-3)[..., None]
        rim = (cv2.dilate(m8, three) > 0) & ~(cv2.erode(m8, three) > 0)
        hidden = rim & (cv2.dilate(wall[a:b, c:d].astype(np.uint8), five) > 0)
        ok = rim & ~hidden & (w_in > 0.05) & (w_out > 0.05)
        ev, eu = np.nonzero(ok)
        step, tint, out = z_in[ok] - z_out[ok], np.linalg.norm(c_in[ok] - c_out[ok], axis=-1), z_out[ok]
        edges.append(((ev + a) * w + eu + c, step, tint))
        cores.append(cv2.erode(np.pad(m8, 1), five)[1:-1, 1:-1] > 0)
        cores[-1] = (cores[-1], a, b, c, d)
        zz, inside_known = z[m & k], (m & k).sum() / m.sum()
        if len(zz) >= 12:
            yy, xx = np.nonzero(m & k)
            A = np.column_stack([xx, yy, np.ones(len(xx))]).astype(np.float64)
            A[:, :2] -= A[:, :2].mean(0)
            coef = np.linalg.lstsq(A, zz.astype(np.float64), rcond=None)[0]
            rough, tilt = float(np.sqrt(np.mean((zz - A @ coef) ** 2))), float(np.hypot(*coef[:2])) * 100.0
            low, mid, high = np.percentile(zz, [10, 50, 90])
        else:
            rough = tilt = low = mid = high = 0.0
        pts = np.column_stack([uu, vv]).astype(np.int32)
        hull = cv2.contourArea(cv2.convexHull(pts)) + 0.5 * len(cv2.convexHull(pts)) + 1.0
        rect = np.sort(cv2.minAreaRect(pts.astype(np.float32))[1]) + 1.0
        some = len(step) > 0
        share = lambda x: float(np.mean(x)) if some else 0.0                                       # noqa: E731
        rows.append([
            score[i], stable[i], *dens[i], np.log(area[i] / 200.0), area[i] / hull, area[i] / (rect[0] * rect[1]), np.log(rect[1] / rect[0]), np.log(rect[0] / 20.0), hidden.sum() / max(1, rim.sum()), inside_known,
            share(step > 0.006), share(np.abs(step) < 0.003), share(step < -0.006), float(np.clip(np.median(step), -0.05, 0.05)) / 0.03 if some else 0.0, float(np.percentile(np.clip(step, -0.05, 0.05), 20)) / 0.03 if some else 0.0,
            share(out < 0.004), mid / 0.05, (high - low) / 0.03, rough / 0.01, min(tilt, 2.0), float((z[m] > 0.004).mean()),
            apart(m, wall[a:b, c:d]), float(np.mean(tint)) / 20.0 if some else 0.0, float(np.percentile(tint, 20)) / 20.0 if some else 0.0, float(col[m].std(0).mean()) / 15.0, min(float(np.linalg.norm(np.median(col[m], axis=0) - wood)) / 30.0, 3.0), float(board[a:b, c:d][m].mean()),
        ])

    def across(c: int, p: int) -> tuple[float, float, float]:
        """c 的边界落在 p 里面的那一段：(占 c 边界的比例, 两侧高度差, 两侧颜色差)。"""
        at, step, tint = edges[c]
        if not len(at):
            return 0.0, 0.0, 0.0
        core, a, b, cc, d = cores[p]
        y, x = at // w, at % w
        on = (y >= a) & (y < b) & (x >= cc) & (x < d)
        on[on] = core[y[on] - a, x[on] - cc]
        return (float(on.mean()), float(np.abs(step[on]).mean()), float(tint[on].mean())) if on.sum() >= 6 else (float(on.mean()), 0.0, 0.0)

    more = []
    for i in range(n):
        kids = np.flatnonzero((inside[:, i] > 0.85) & (area < 0.92 * area[i]) & (area > 0.06 * area[i]))
        folks = np.flatnonzero((inside[i] > 0.85) & (area > 1.09 * area[i]))
        cuts = [(k, *across(k, i)) for k in kids]
        best = max(cuts, key=lambda t: t[1] * min(t[2] / 0.01, 2.0), default=None)              # 里面最像"两样东西的分界"的那道边
        voted = max(kids, key=lambda k: dens[k, 1], default=None)
        pair = (0.0, 0.0, 0.0)
        order = sorted(kids, key=lambda k: -dens[k, 1] * area[k] ** 0.5)[:8]
        for x, a in enumerate(order):
            for b in order[:x]:
                if inter[a, b] < 0.15 * min(area[a], area[b]):
                    cover = (area[a] + area[b] - inter[a, b]) / area[i]
                    pair = max(pair, (cover * (dens[a, 1] + dens[b, 1]), cover, min(dens[a, 1], dens[b, 1])))
        small = min(folks, key=lambda f: area[f], default=None)
        up = max(folks, key=lambda f: dens[f, 1], default=None)
        mine = across(i, small) if small is not None else (0.0, 0.0, 0.0)
        rest = 0.0                      # 上一级去掉自己，剩下的正好是另一个候选：多半真是两样东西
        if small is not None:
            left = area[small] - inter[i, small]
            also = [f for f in np.flatnonzero((inside[:, small] > 0.8) & (inside[:, i] < 0.2)) if f != small]
            rest = max((float((inter[f, small] - inter[f, i]) / max(left, area[f])) * dens[f, 1] for f in also), default=0.0)
        clash = [inter[i, j] / min(area[i], area[j]) for j in range(n) if j != i and 0.2 < inter[i, j] / min(area[i], area[j]) < 0.8]
        more.append([
            float(np.minimum(flat[kids].sum(0), 1.0) @ flat[i]) / area[i] if len(kids) else 0.0, min(len(kids), 10) / 5.0, float(dens[voted, 1]) if voted is not None else 0.0, float(area[voted] / area[i]) if voted is not None else 0.0,
            *((best[1], min(best[2] / 0.01, 4.0), best[3] / 20.0) if best else (0.0, 0.0, 0.0)), pair[1], pair[2],
            float(area[i] / area[small]) if small is not None else 0.0, float(dens[small, 1]) if small is not None else 0.0, float(dens[up, 1]) if up is not None else 0.0, mine[0], min(mine[1] / 0.01, 4.0), mine[2] / 20.0, rest,
            min(len(folks), 10) / 5.0, max(clash, default=0.0), float(dens[i, 1] - max((dens[k, 1] for k in (*kids, *folks)), default=0.0)),
        ])
    return np.nan_to_num(np.concatenate([np.array(rows, np.float32), np.array(more, np.float32)], axis=1), posinf=0.0, neginf=0.0)


class OutlineNet:
    def __init__(self, path: Path = WEIGHTS) -> None:
        z = np.load(path)
        self.nets = [{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}/")} for i in range(int(z["count"]))]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """每个轮廓正好是一个完整物体的概率 (N,)。"""
        total = np.zeros(len(x))
        for net in self.nets:
            h = np.clip((x - net["mid"]) / net["scale"], -4.0, 4.0)
            for k in ("f0", "f1"):
                h = np.maximum(h @ net[k + "w"] + net[k + "b"], 0.0)
            total += (h @ net["f2w"] + net["f2b"])[:, 0]
        return 1.0 / (1.0 + np.exp(-total / len(self.nets)))


@functools.cache
def outline_net() -> OutlineNet:
    return OutlineNet()


LEAST = 0.25                # 比这还不像一个物体的不要
CLASH = 0.25                # 两个轮廓重叠超过小的那个的这么多，只能留一个


def choose(p: np.ndarray, area: np.ndarray, inter: np.ndarray, least: float = LEAST, power: float = 0.5) -> list[int]:
    """挑出互不重叠的一组，让 Σ (p - least) × 面积^power 最大：先从最好的挑起，再试着一个换几个、几个换一个。"""
    worth = (p - least) * area**power
    clash = inter > CLASH * np.minimum(area[:, None], area[None])
    np.fill_diagonal(clash, False)
    chosen: set[int] = set()
    for i in np.argsort(-p):
        if worth[i] > 0 and not any(clash[i, j] for j in chosen):
            chosen.add(int(i))
    better = True
    while better:
        better = False
        for i in range(len(p)):
            if i in chosen or worth[i] <= 0:
                continue
            out = {j for j in chosen if clash[i, j]}
            fill, gain = {i}, worth[i] - sum(worth[j] for j in out)
            for j in np.argsort(-worth):             # 换掉以后空出来的地方，再补上别的
                if worth[j] > 0 and j not in chosen and j not in fill and not any(clash[j, x] for x in (chosen - out) | fill):
                    fill.add(int(j))
                    gain += worth[j]
            if gain > 1e-9:
                chosen, better = (chosen - out) | fill, True
    return sorted(chosen, key=lambda i: -area[i])

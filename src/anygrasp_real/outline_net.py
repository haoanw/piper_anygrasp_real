"""从 SAM 的候选轮廓里挑出一个个物体：给每个轮廓打分（它是不是正好一个完整的物体），再挑出互不重叠、总分最高的一组。

SAM 几乎总能给出对的轮廓，但同时也给出零件和挨在一起的一堆，难的是挑。打分网络用仿真照片训练（tools/train_outlines.py）：
东西紧挨着、倒成一堆、互相压着，正确答案是知道的。

两种网络一起投票：
- OutlineNet：每个轮廓 48 个数字，各看各的。权重在 outline_net.npz，只用 numpy。
- SceneNet：每个轮廓再加一张 48x48 的小图（形状、高度、颜色差），而且同一张照片里的候选互相参考（谁包含谁、重叠多少）。
  权重在 scene_net.npz，用 torch 算；没有这个文件就只用前一种。用 tools/train_scene.py 训练。
"""

from __future__ import annotations

import functools
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).with_name("outline_net.npz")
SCENE_WEIGHTS = Path(__file__).with_name("scene_net.npz")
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


    def logit(self, x: np.ndarray) -> np.ndarray:
        p = np.clip(self(x), 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p))


@functools.cache
def outline_net() -> OutlineNet:
    return OutlineNet()


PICTURE = 48                # 小图的边长


def pictures(masks: np.ndarray, height: np.ndarray, known: np.ndarray, lab: np.ndarray) -> np.ndarray:
    """每个候选轮廓周围的小图 (N, 7, 48, 48) int8：轮廓、高度、量没量到、和轮廓里平均颜色差多少（3 层）、颜色的边缘。"""
    N = PICTURE
    hh, kn = np.where(known, np.clip(np.nan_to_num(height), -0.02, 0.12), 0.0).astype(np.float32), known.astype(np.float32)
    lab = lab.astype(np.float32)
    calm = cv2.GaussianBlur(lab, (0, 0), 0.8)
    edge = np.sqrt(sum(cv2.Sobel(calm[..., c], cv2.CV_32F, *d) ** 2 for c in range(3) for d in ((1, 0), (0, 1)))) / 4.0
    pic = np.zeros((len(masks), 7, N, N), np.int8)
    for i, m in enumerate(masks):
        v, u = np.nonzero(m)
        cy, cx = (v.min() + v.max()) / 2, (u.min() + u.max()) / 2
        side = max(36.0, 1.4 * (max(np.ptp(v), np.ptp(u)) + 1))
        g = (np.arange(N) + 0.5) / N * side - side / 2
        k = max(1, int(side / N)) | 1
        r = int(side / 2) + k + 2
        y0, x0 = max(0, int(cy) - r), max(0, int(cx) - r)
        cut = (slice(y0, int(cy) + r + 2), slice(x0, int(cx) + r + 2))
        mx, my = np.meshgrid((cx + g).astype(np.float32) - x0, (cy + g).astype(np.float32) - y0)
        small = lambda a: cv2.remap(cv2.blur(a[cut], (k, k)) if k > 1 else a[cut], mx, my, cv2.INTER_LINEAR, borderValue=0)          # noqa: E731, B023
        shape, seen, mean = small(m.astype(np.float32)), small(kn), lab[m].mean(0)
        color = [small(lab[..., c] - mean[c]) / 50.0 for c in range(3)]
        pic[i] = np.clip(np.stack([shape, small(hh) / np.maximum(seen, 0.05) / 0.12, seen, *color, small(edge) / 40.0]), -1, 1) * 127
    return pic


def pairs(area: np.ndarray, inter: np.ndarray) -> np.ndarray:
    """候选两两之间的关系 (N, N, 5)：我有多少在它里面、它有多少在我里面、重合度、它比我大多少、是不是自己。"""
    a = np.maximum(area.astype(np.float32), 1.0)
    return np.stack([inter / a[:, None], inter / a[None], inter / (a[:, None] + a[None] - inter), np.clip(np.log(a[None] / a[:, None]) / 3.0, -1.5, 1.5), np.eye(len(a))], -1).astype(np.float32)


def scene_model(ch: int, d: int, rel: int, drop: float = 0.3):
    """SceneNet 里的一个网络（torch）。小图过几层卷积，和 48 个数字拼起来，再过 rel 层"互相参考"，每个候选出一个分。"""
    import torch
    from torch import nn

    class Block(nn.Module):
        """注意力：往哪看、看多少由两个轮廓怎么套着来定。"""

        def __init__(self, heads: int = 4) -> None:
            super().__init__()
            self.h = heads
            self.n1, self.n2, self.qkv, self.o = nn.LayerNorm(d), nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
            self.bias = nn.Sequential(nn.Linear(5, 24), nn.ReLU(), nn.Linear(24, 2 * heads))
            self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.ReLU(), nn.Dropout(0.1), nn.Linear(2 * d, d))
            self.drop = nn.Dropout(0.1)

        def forward(self, t, pair, pad):
            B, M, _ = t.shape
            q, k, v = self.qkv(self.n1(t)).reshape(B, M, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
            add, gate = self.bias(pair).permute(0, 3, 1, 2).chunk(2, 1)
            a = ((q @ k.transpose(-1, -2)) / (d // self.h) ** 0.5 + add).masked_fill(pad[:, None, None], -1e4).softmax(-1) * torch.sigmoid(gate)
            t = t + self.drop(self.o((a @ v).transpose(1, 2).reshape(B, M, d)))
            return t + self.drop(self.ff(self.n2(t)))

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            conv = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())          # noqa: E731
            self.cnn = nn.Sequential(conv(7, ch), nn.MaxPool2d(2), conv(ch, 2 * ch), nn.MaxPool2d(2), conv(2 * ch, 2 * ch), conv(2 * ch, 2 * ch), nn.MaxPool2d(2), conv(2 * ch, 3 * ch), nn.MaxPool2d(2))
            self.join = nn.Sequential(nn.Dropout(drop), nn.Linear(27 * ch + 48, d), nn.ReLU(), nn.Dropout(drop))
            self.first = nn.Linear(d, 1)
            self.rel = nn.ModuleList([Block() for _ in range(rel)])
            self.last = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

        def forward(self, pic, x, pair, pad, at):
            """pic (K, 7, 48, 48) 在 ±1；x (K, 48)；pair (B, M, M, 5)；pad (B, M)；at：K 个候选各在第几张照片的第几个。返回 (自己看自己的分, 互相参考以后的分)。"""
            t = self.join(torch.cat([self.cnn(pic).flatten(1), x], 1))
            alone = self.first(t)[:, 0]
            g = t.new_zeros(*pad.shape, t.shape[1])
            g[at] = t
            for b in self.rel:
                g = b(g, pair, pad)
            return alone, alone + self.last(g[at])[:, 0]

    return Model()


class SceneNet:
    """同一张照片里的候选一起打分。"""

    def __init__(self, path: Path = SCENE_WEIGHTS) -> None:
        import torch

        z = np.load(path)
        self.nets, self.on = [], "cpu"
        for i in range(int(z["count"])):
            ch, d, rel, color = (int(v) for v in z[f"{i}/size"])
            net = scene_model(ch, d, rel)
            net.load_state_dict({k.split("/", 2)[2]: torch.from_numpy(z[k]) for k in z.files if k.startswith(f"{i}/w/")})
            self.nets.append((net.eval(), torch.from_numpy(z[f"{i}/mid"]), torch.from_numpy(z[f"{i}/scale"]), bool(color)))

    def logit(self, pic: np.ndarray, x: np.ndarray, area: np.ndarray, inter: np.ndarray, device: str = "cpu") -> np.ndarray:
        """每个候选的分数 (N,)。device: 在哪算；显卡没地方了、出错了，就改用处理器（慢零点几秒，结果一样）。"""
        try:
            return self._logit(pic, x, area, inter, device)
        except RuntimeError:                # 显存不够也是一种 RuntimeError
            if device == "cpu":
                raise
            return self._logit(pic, x, area, inter, "cpu")

    def _logit(self, pic: np.ndarray, x: np.ndarray, area: np.ndarray, inter: np.ndarray, device: str) -> np.ndarray:
        import torch

        if device != self.on:
            self.on = None                  # 网络是原地搬的。搬到一半显存满了，就两边都有，下次不管在哪算都要重新搬
            self.nets, self.on = [(n.to(device), m.to(device), s.to(device), c) for n, m, s, c in self.nets], device
        with torch.inference_mode():
            p, f = torch.from_numpy(pic).to(device).float() / 127, torch.from_numpy(x.astype(np.float32)).to(device)
            pair, pad = torch.from_numpy(pairs(area, inter)).to(device)[None], torch.zeros(1, len(x), dtype=torch.bool, device=device)
            at = (torch.zeros(len(x), dtype=torch.long, device=device), torch.arange(len(x), device=device))
            gray = torch.cat([p[:, :3], torch.zeros_like(p[:, 3:])], 1)
            total = 0.0
            for net, mid, scale, color in self.nets:
                g, h = p if color else gray, ((f - mid) / scale).clamp(-4, 4)
                total = total + sum(net(q, h, pair, pad, at)[1] for q in (g, g.flip(3))) / 2.0
            return (total / len(self.nets)).float().cpu().numpy().astype(np.float64)


@functools.cache
def scene_net() -> SceneNet | None:
    return SceneNet() if SCENE_WEIGHTS.exists() else None


SCENE_SHARE = 2.0 / 3.0     # 两种网络一起投票时，SceneNet 占多少


def whole(masks: np.ndarray, x: np.ndarray, height: np.ndarray, known: np.ndarray, lab: np.ndarray, device: str = "cpu") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每个候选正好是一个完整物体的概率。返回 (概率, 面积, 两两重叠的面积)，后两个按隔一个像素取一个算。"""
    flat = masks[:, ::2, ::2].reshape(len(masks), -1).astype(np.float32)
    area, inter = np.maximum(flat.sum(1), 1.0), flat @ flat.T
    z, scene = outline_net().logit(x), scene_net()
    if scene is not None:
        z = (1.0 - SCENE_SHARE) * z + SCENE_SHARE * scene.logit(pictures(masks, height, known, lab), x, area, inter, device)
    return 1.0 / (1.0 + np.exp(-z)), area, inter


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

"""木板平面校准 + SAM 撒点分割：不依赖类别、也不只依赖深度，把木板上任意物体的轮廓分出来。

这里的点和相机位姿全部在木板坐标系里（z=0 是木板上表面，见 BenchConfig.T_left_board）。
"""

from __future__ import annotations

import dataclasses
import functools
import gc

import cv2
import numpy as np

from .cameras import CameraView
from .config import BenchConfig
from .outline_net import apart, choose, describe, whole


class SensingError(RuntimeError):
    """画面或深度不足以安全规划（相机刚启动、手臂或人挡住等），需要处理后重拍，而不是硬规划。"""


@dataclasses.dataclass(frozen=True)
class BoardFit:
    """一台相机实测到的木板平面 z = a*x + b*y + c（木板坐标系，米；标定准的话接近 0）。"""

    a: float
    b: float
    c: float
    inliers: int
    noise_m: float

    def height(self, pts: np.ndarray) -> np.ndarray:
        """点高出实测板面多少（米）。"""
        return pts[:, 2] - (self.a * pts[:, 0] + self.b * pts[:, 1] + self.c)


def in_board(pts: np.ndarray, cfg: BenchConfig, margin_m: float = 0.0) -> np.ndarray:
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    return (
        (pts[:, 0] >= x0 - margin_m)
        & (pts[:, 0] <= x1 + margin_m)
        & (pts[:, 1] >= y0 - margin_m)
        & (pts[:, 1] <= y1 + margin_m)
    )


def fit_board_plane(pts: np.ndarray, cfg: BenchConfig, max_tilt: float = 0.035, max_offset_m: float = 0.010) -> BoardFit | None:
    """从一台相机的点云里拟合木板平面；看不清板面、或板面离标定位置太远（相机、木板被动过）时返回 None。

    每台相机的深度每次开机都有 1~3 mm 的整体漂移，薄物体的高度必须相对"这台相机这次测到的板面"来算。
    """
    P = pts[in_board(pts, cfg) & (np.abs(pts[:, 2]) < 0.025)]
    if len(P) < 1500:
        return None
    rng = np.random.default_rng(0)
    S = P if len(P) <= 4000 else P[rng.choice(len(P), 4000, replace=False)]
    tri = S[rng.integers(0, len(S), (240, 3))]
    A = np.concatenate([tri[:, :, :2], np.ones((len(tri), 3, 1))], axis=2)
    ok = np.abs(np.linalg.det(A)) > 2e-3
    if not ok.any():
        return None
    C = np.linalg.solve(A[ok], tri[ok][:, :, 2:3])[..., 0]
    mid = np.array([np.mean(cfg.board["x_range_m"]), np.mean(cfg.board["y_range_m"]), 1.0])
    C = C[(np.hypot(C[:, 0], C[:, 1]) < max_tilt) & (np.abs(C @ mid) < max_offset_m)]
    if not len(C):
        return None
    votes = (np.abs(S[:, 2][None] - (C[:, :2] @ S[:, :2].T + C[:, 2:3])) < 0.003).sum(axis=1)
    # 大物体的平顶也会得很多票：在得票接近最多的平面里取最低的那个，才是板面
    top = np.flatnonzero(votes >= 0.6 * votes.max())
    c = C[top[np.argmin(C[top] @ mid)]]
    Q = P
    for _ in range(6):
        e = P[:, 2] - P[:, :2] @ c[:2] - c[2]
        Q = P[np.abs(e) < 0.0035]
        if len(Q) < 1000:
            return None
        c = np.linalg.lstsq(np.c_[Q[:, :2], np.ones(len(Q))], Q[:, 2], rcond=None)[0]
    if np.hypot(c[0], c[1]) > max_tilt or abs(float(c @ mid)) > max_offset_m:
        return None
    noise = float((Q[:, 2] - Q[:, :2] @ c[:2] - c[2]).std())
    return BoardFit(float(c[0]), float(c[1]), float(c[2]), len(Q), noise)


def register_to_board(pts: np.ndarray, fit: BoardFit | None, cfg: BenchConfig, margin_m: float = 0.02) -> np.ndarray:
    """木板范围内的点：高度改成"高出这台相机实测板面多少"（范围外不动）。"""
    if fit is None or len(pts) == 0:
        return pts
    out = pts.copy()
    zone = in_board(pts, cfg, margin_m)
    out[zone, 2] = fit.height(pts[zone])
    return out


def roi_polygon(view: CameraView, cfg: BenchConfig, z: float) -> np.ndarray:
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    corners = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], dtype=np.float64)
    return np.round(view.project(corners)).astype(np.int32)


def polygon_mask(shape: tuple[int, int], *polys: np.ndarray) -> np.ndarray:
    m = np.zeros(shape, dtype=np.uint8)
    pts = np.concatenate(polys) if len(polys) > 1 else polys[0]
    cv2.fillPoly(m, [cv2.convexHull(pts) if len(polys) > 1 else pts], 1)
    return m > 0


DARK = 45                      # 画面里最亮的那些地方也不到这么亮，就是没开灯。真机照片：开着灯 166 以上，关了灯 16；调暗到 30 开始漏认


def check_light(view: CameraView) -> None:
    """深度相机黑着灯也量得到，但轮廓认不出来，空的和有东西的分不清：不如直说。"""
    if float(np.percentile(cv2.cvtColor(view.rgb_bgr[::3, ::3], cv2.COLOR_BGR2GRAY), 95)) < DARK:
        raise SensingError("太暗了，看不清木板。先把灯打开")


def board_visibility(view: CameraView, cfg: BenchConfig, blocked: np.ndarray) -> tuple[float, float]:
    """返回 (画面内没被手臂挡住的板面比例, 这部分里有深度的比例)。"""
    roi = polygon_mask(view.depth_m.shape, roi_polygon(view, cfg, 0.0))
    free = roi & ~blocked
    n = int(free.sum())
    return n / max(1, int(roi.sum())), float(np.isfinite(view.depth_m[free]).mean()) if n else 0.0


@dataclasses.dataclass
class Outline:
    """SAM 给出的一个轮廓。

    每个提示点 SAM 都给三个答案。整个物体大多出自中间那个，零件出自第三个，挨在一起的一堆出自第一个；
    votes 是有多少个点的第一、二、三个答案就是这个轮廓，用来判断它是一个物体，还是一堆东西或者一个零件。
    """

    mask: np.ndarray           # (H, W)
    score: float               # SAM 自己预测的准确度
    stable: float              # 稳定度：阈值上下浮动时轮廓基本不变，才是真正的边界
    votes: tuple[int, int, int]

    @property
    def good(self) -> bool:
        """边界又准又稳；不好的只当线索用。"""
        return self.score > GOOD[0] and self.stable > GOOD[1]

    @property
    def whole(self) -> int:
        return self.votes[1]

    @functools.cached_property
    def area(self) -> int:
        return int(self.mask.sum())


SAM_NAME = "facebook/sam-vit-base"
GOOD = (0.86, 0.88)            # 预测的准确度、稳定度
DOUBTFUL = (0.70, 0.80)
SAME = 0.88                    # 重合到这么多就是同一个轮廓
_sam_loaded: dict[str, tuple] = {}


def _load_sam(device: str) -> tuple:
    """(模型, 预处理)，只加载一次。显卡常常同时在跑训练，最多只占 3G 显存。"""
    import torch
    from transformers import SamModel, SamProcessor

    if device not in _sam_loaded:
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(min(1.0, 3.2e9 / torch.cuda.get_device_properties(0).total_memory))
        _sam_loaded[device] = (SamModel.from_pretrained(SAM_NAME, local_files_only=True).to(device).eval(), SamProcessor.from_pretrained(SAM_NAME, local_files_only=True))
    return _sam_loaded[device]


def warm_up_sam() -> bool:
    """先把模型读进来、空跑一遍，第一张照片就不用等。返回是不是在显卡上。"""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        _sam_outlines(np.zeros((240, 320, 3), np.uint8), np.array([[160.0, 120.0]]), device)
    except torch.cuda.OutOfMemoryError:
        return False
    return device == "cuda"


def _sam_outlines(crop: np.ndarray, points: np.ndarray, device: str) -> list[tuple[np.ndarray, float, float, tuple[int, int, int]]]:
    """在裁剪图 (h, w, 3) 的每个提示点 (N, 2) 上问 SAM，合并重复的答案，返回 [(轮廓, 分数, 稳定度, votes)]。"""
    import torch
    from PIL import Image

    model, processor = _load_sam(device)
    batch = 16 if device == "cuda" else 64
    ch, cw = crop.shape[:2]
    with torch.inference_mode():
        enc = processor(Image.fromarray(crop), return_tensors="pt").to(device)
        rh, rw = (int(v) for v in enc["reshaped_input_sizes"][0])
        pts = torch.tensor(points * [rw / cw, rh / ch], dtype=torch.float32, device=device)
        emb = model.get_image_embeddings(enc["pixel_values"])
        low, iou, stable, which = [], [], [], []
        for i in range(0, len(pts), batch):
            p = pts[i : i + batch][None, :, None, :]
            out = model(image_embeddings=emb, input_points=p, input_labels=torch.ones(p.shape[:3], dtype=torch.long, device=device), multimask_output=True)
            logit, q = out.pred_masks[0].flatten(0, 1)[:, : -(-rh // 4), : -(-rw // 4)], out.iou_scores[0].flatten()       # 裁掉补边
            st = (logit > 1).flatten(1).sum(1).float() / (logit > -1).flatten(1).sum(1).clamp(min=1).float()
            keep = torch.nonzero((q > DOUBTFUL[0]) & (st > DOUBTFUL[1]))[:, 0]
            low.append(logit[keep])
            iou.append(q[keep])
            stable.append(st[keep])
            which.append(keep % 3)
        low, iou, stable, which = torch.cat(low), torch.cat(iou), torch.cat(stable), torch.cat(which)
        if not len(low):
            return []
        good = (iou > GOOD[0]) & (stable > GOOD[1])
        order = torch.argsort(good.float() * 2.0 + iou, descending=True)
        low, iou, stable, which = low[order], iou[order].cpu().numpy(), stable[order].cpu().numpy(), which[order].cpu().numpy()
        flat = (low > 0).flatten(1).float()
        inter, size = (flat @ flat.T).cpu().numpy(), flat.sum(1).cpu().numpy()
        same = inter > SAME * (size[:, None] + size[None] - inter)
        left, first, votes = np.ones(len(size), dtype=bool), [], []
        for i in range(len(size)):           # 好的、分数高的在前，和它一样的都归到它名下
            if left[i]:
                mine = left & same[i]
                left &= ~mine
                first.append(i)
                votes.append(tuple(int(v) for v in np.bincount(which[mine], minlength=3)))
        up = torch.nn.functional.interpolate(low[first][None], (ch, cw), mode="bilinear", align_corners=False)[0] > 0
        return [(m, float(iou[i]), float(stable[i]), v) for i, m, v in zip(first, up.cpu().numpy(), votes)]


OVER_PX = 60                # 认物体时，木板外面多看这么宽（约 7 厘米）


def sam_outlines(view: CameraView, cfg: BenchConfig, blocked: np.ndarray, step_px: int = 11) -> list[Outline]:
    """在木板范围内均匀撒点提示 SAM，返回木板附近所有不重复的轮廓：物体、物体的零件，也有木纹、边框和挨在一起的一堆。"""
    import torch

    H, W = view.depth_m.shape
    base, raised = roi_polygon(view, cfg, 0.0), roi_polygon(view, cfg, 0.12)
    hull = polygon_mask((H, W), base, raised)   # 高物体的顶部会伸出板面轮廓
    vs, us = np.nonzero(hull)
    # 东西可以伸出木板的边，轮廓不能在那里被切断。长边决定缩放，左右放宽不影响清晰度
    y0, y1, x0, x1 = max(0, vs.min() - 12), min(H, vs.max() + OVER_PX), max(0, us.min() - OVER_PX), min(W, us.max() + OVER_PX)
    grid = [(x - x0, y - y0) for y in range(y0 + step_px // 2, y1, step_px) for x in range(x0 + step_px // 2, x1, step_px)
            if hull[y, x] and not blocked[y, x]]
    if not grid:
        return []
    crop, points = view.rgb[y0:y1, x0:x1], np.array(grid, dtype=np.float64)
    try:
        found = _sam_outlines(crop, points, "cuda" if torch.cuda.is_available() else "cpu")
    except torch.cuda.OutOfMemoryError:      # 显存被训练占满了：慢一点，但结果一样
        print("[感知] 显存不够，这次用 CPU 识别。", flush=True)
        _sam_loaded.pop("cuda", None)
        gc.collect()
        torch.cuda.empty_cache()
        found = _sam_outlines(crop, points, "cpu")
    out, most = [], 0.6 * polygon_mask((H, W), base).sum()
    for m, *rest in found:
        full = np.zeros((H, W), dtype=bool)
        full[y0:y1, x0:x1] = m
        o = Outline(full, *rest)
        if 50 <= o.area <= most and (full & hull).sum() >= 0.5 * o.area:
            out.append(o)
    return out


SHADOW_PX = 61              # 高的东西的影子，离它不会超过这么宽的一圈（30 像素，约 3 厘米）
EDGE_COLOR, EDGE_M = 4.0, 0.004      # 边界两侧的颜色、高度都差不到这么多，就没有边（真机：东西的边颜色至少差 11；影子不到 2.5，高度也差不到 3 毫米）


@dataclasses.dataclass
class Candidates:
    """可能是物体的轮廓，连同挑选时要看的东西。"""

    outlines: list[Outline]
    lab: np.ndarray            # (H, W, 3) 颜色
    board: np.ndarray          # (H, W) 木板的范围
    wood: np.ndarray           # 木板的颜色


CABLE_M, CABLE_PX, CABLE_LONG_PX = 0.05, 21, 80       # 手臂的线缆垂下来，也在板面上方这么高，比这细，看得见的一段比这长


def hanging_cable(view: CameraView, cfg: BenchConfig, height: np.ndarray, blocked: np.ndarray) -> np.ndarray:
    """(H, W) 手臂自己的线缆挡住的像素。它悬在木板上方：又细又长，两边都比它矮一大截，两头都连着手臂或者伸到木板外面（竖着的笔有一头立在木板上）。绝不能当成要抓的东西。"""
    H, W = height.shape
    h = np.where(blocked, 0.0, np.nan_to_num(height)).astype(np.float32)
    high = (h > CABLE_M).astype(np.uint8)
    thin = cv2.morphologyEx(high & ~cv2.morphologyEx(high, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CABLE_PX, CABLE_PX))), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    out, wide = np.zeros((H, W), dtype=bool), lambda m, k: cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0          # noqa: E731
    board = polygon_mask((H, W), roi_polygon(view, cfg, 0.0), roi_polygon(view, cfg, 0.12))
    ends = wide(blocked, 9) | ~wide(polygon_mask((H, W), roi_polygon(view, cfg, 0.0)), 41)
    ends[:3] = ends[-3:] = ends[:, :3] = ends[:, -3:] = True
    n, label, box, _ = cv2.connectedComponentsWithStats(thin)
    for i in range(1, n):
        x, y, w, d, area = box[i]
        if np.hypot(w, d) < CABLE_LONG_PX or area > np.hypot(w, d) * CABLE_PX * 1.6:
            continue
        m = label == i
        ring = wide(m, 17) & ~wide(m, 7) & ~blocked & np.isfinite(height)
        mine = cv2.blur(h * m, (25, 25)) / np.maximum(cv2.blur(m.astype(np.float32), (25, 25)), 1e-3)
        if (m & board).sum() > 0.25 * area and cv2.connectedComponents(wide(m & ends, 3).astype(np.uint8))[0] > 2 and ring.sum() > 100 and (h[ring] < mine[ring] - 0.04).mean() > 0.75:
            out |= m
    return wide(out, 7) if out.any() else out


def over_board(view: CameraView, cfg: BenchConfig, height: np.ndarray) -> np.ndarray:
    """(H, W) 每个像素看到的那一点，是不是真在木板上方。站在远边的高东西，照片里会伸出木板的轮廓，按照片算就漏掉了。"""
    vv, uu = np.mgrid[0 : height.shape[0], 0 : height.shape[1]]
    ray = np.stack([(uu - view.cx) / view.fx, (vv - view.cy) / view.fy, np.ones(height.shape)], axis=-1) @ view.T_left_cam[:3, :3].T
    o = view.T_left_cam[:3, 3]
    return in_board((o + ((np.nan_to_num(height) - o[2]) / ray[..., 2])[..., None] * ray).reshape(-1, 3), cfg).reshape(height.shape)


def candidates(view: CameraView, cfg: BenchConfig, outlines: list[Outline], height: np.ndarray, blocked: np.ndarray) -> Candidates:
    """去掉木纹、边框、影子、手臂，剩下的可能是物体、物体的零件，也可能是挨在一起的一堆。"""
    H, W = height.shape
    grow = lambda m, k: cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0      # noqa: E731
    board = polygon_mask((H, W), roi_polygon(view, cfg, 0.0))
    inner = cv2.erode(board.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    seen, h, above = np.isfinite(height), np.nan_to_num(height), over_board(view, cfg, height)
    lab = cv2.cvtColor(view.rgb_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)

    def in_reach(o: Outline) -> bool:
        """不是手臂，也确实在木板上。散成几片、中间隔着的又不是更高的东西，也不会是一个物体。"""
        if (o.mask & blocked).sum() > 0.25 * o.area or (o.mask & (inner | above)).sum() < 0.3 * o.area:
            return False
        over = seen & (h > np.median(h[o.mask]) + 0.004)
        return apart(o.mask, blocked | over) < 0.1

    own = [o for o in outlines if in_reach(o)]
    tall, high = (np.logical_or.reduce([o.mask for o in own if np.median(h[o.mask]) > m] or [np.zeros((H, W), dtype=bool)]) & ~blocked for m in (0.008, 0.02))
    bare = board & ~blocked & seen & (np.abs(h) < 0.004) & ~grow(tall, 9)
    wood = np.median(lab[bare if bare.sum() > 200 else board & ~blocked], axis=0)

    def in_a_hole(o: Outline) -> bool:
        """正好在一样大得多的东西的洞里。"""
        v, u = np.argwhere(o.mask)[len(o.mask[o.mask]) // 2]
        for q in own:
            if q.area > 4 * o.area and not q.mask[v, u] and (q.mask & o.mask).sum() < 0.2 * o.area:
                box = (slice((a := np.flatnonzero(q.mask.any(1)))[0], a[-1] + 1), slice((b := np.flatnonzero(q.mask.any(0)))[0], b[-1] + 1))
                rim, _ = cv2.findContours(q.mask[box].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                full = np.zeros(q.mask.shape, np.uint8)
                cv2.drawContours(full[box], rim, -1, 1, -1)
                if (full[o.mask] > 0).mean() > 0.9:
                    return True
        return False

    def is_board(o: Outline) -> bool:
        """平的，颜色又和木板一样：木纹、边框，还有被旁边高的东西罩在阴影里的木板。旁边没有高的东西，灰的就不是影子，是薄钢片之类。"""
        m = o.mask & ~blocked
        # 旁边高的东西会把这里的深度带高（D435 的模糊），先扣掉
        real = (h - _blur(np.where(tall & ~o.mask, h, 0.0))) / np.maximum(_blur(o.mask | ~tall), 0.2)
        up = np.where(seen, real, 0.0)[m]
        if np.median(up) >= 0.005:
            return False
        c = np.median(lab[m], axis=0)
        darker, tint = wood[0] - c[0], np.linalg.norm(c[1:] - wood[1:] * np.clip(c[0] / max(wood[0], 1.0), 0.0, 1.2))
        # 紧贴着高东西的都当影子：深度会被它带高，不可信。高的拿走以后会重新认，真有薄东西也漏不掉
        near = lambda k, what: bool((grow(o.mask, k) & what & ~o.mask).any())        # noqa: E731
        shaded = 0.0 < darker < 30.0 and tint < 8.0 and (near(9, high) or (np.percentile(up, 90) < 0.0075 and near(SHADOW_PX, tall | blocked)))
        shaded = shaded or -4.0 < darker < 30.0 and tint < 12.0 and in_a_hole(o)          # 从洞里看见的木板
        return bool(np.linalg.norm(c - wood) < 7.0 or shaded or (o.mask & inner).sum() < 0.55 * o.area)

    return Candidates([o for o in own if not is_board(o)], lab, board, wood)


def has_edge(mask: np.ndarray, lab: np.ndarray, height: np.ndarray, blocked: np.ndarray, rise: float = EDGE_M) -> bool:
    """轮廓有没有真正的边：至少有一段，里外的颜色明显不同，或者里面高出 rise。影子、深度模糊鼓起来的一块是慢慢过渡的，没有边。"""
    v, u = np.nonzero(mask)
    box = (slice(max(0, v.min() - 6), v.max() + 7), slice(max(0, u.min() - 6), u.max() + 7))
    m, x = mask[box], np.dstack([lab[box], np.nan_to_num(height[box]) * (EDGE_COLOR / EDGE_M)]).astype(np.float32)
    out = ~m & ~blocked[box]
    mean = lambda on: cv2.blur(x * on[..., None], (9, 9)) / np.maximum(cv2.blur(on.astype(np.float32), (9, 9)), 1e-3)[..., None]        # noqa: E731
    step = (mean(m) - mean(out))[m & ~(cv2.erode(np.pad(m, 1).astype(np.uint8), np.ones((3, 3), np.uint8))[1:-1, 1:-1] > 0) & (cv2.blur(out.astype(np.float32), (9, 9)) > 0.05)]
    return not len(step) or max(np.percentile(np.linalg.norm(step[:, :3], axis=1), 80), np.percentile(step[:, 3], 80) * EDGE_M / rise) >= EDGE_COLOR


SURE = 0.75    # 网络有这么大把握的，颜色和木板再像也算东西。没训练过的真机照片里，矮的假东西最高 0.62；反光的薄钢圈照出木头的颜色，是 0.89


def split_objects(view: CameraView, cfg: BenchConfig, outlines: list[Outline], height: np.ndarray, blocked: np.ndarray) -> tuple[list[np.ndarray], list[bool]]:
    """从 SAM 的轮廓里挑出一个个物体，从大到小。返回 ((H, W) 轮廓, 每个是不是很有把握)。height: (H, W) 高出板面的高度（米），没有深度处为 NaN。"""
    c = candidates(view, cfg, outlines, height, blocked)
    if not c.outlines:
        return [], []
    masks = np.stack([o.mask for o in c.outlines])
    x = describe(masks, *(np.array([getattr(o, f) for o in c.outlines], dtype=np.float32) for f in ("score", "stable", "votes")), height, c.lab, blocked, c.board, c.wood)
    p, area, inter = whole(masks, x, height, np.isfinite(height) & ~blocked, c.lab, "cuda" if "cuda" in _sam_loaded else "cpu")
    keep = [i for i in choose(p, area, inter) if has_edge(masks[i], c.lab, height, blocked)]
    return [masks[i] for i in keep], [bool(p[i] >= SURE) for i in keep]


def contrast(view: CameraView, mask: np.ndarray, exclude: np.ndarray) -> float:
    """轮廓内外的平均颜色差（Lab 距离）：没有高度的轮廓要靠它和木纹区分开。"""
    m = mask.astype(np.uint8)
    ring = (cv2.dilate(m, np.ones((19, 19), np.uint8)) > 0) & ~(cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0) & ~exclude
    if ring.sum() < 30:
        return 0.0
    lab = cv2.cvtColor(view.rgb_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    return float(np.linalg.norm(np.median(lab[mask], axis=0) - np.median(lab[ring], axis=0)))


def grow_to_full_height(groups: list[np.ndarray], height: np.ndarray, blocked: np.ndarray, reach_px: int = 60) -> list[np.ndarray]:
    """SAM 只分出物体的一部分时（黑色物体、贴着夹爪），把与它相连、同样高的像素补进来。

    边缘拖影也是相连的高点，但它往外迅速变矮（实测不到物体高度的 45%），所以用 65% 高度把两者分开。
    """
    out = []
    taken = np.logical_or.reduce(groups) if groups else None
    for g in groups:
        h = height[g]
        h = h[np.isfinite(h)]
        top = float(np.percentile(h, 90)) if len(h) >= 10 else 0.0
        if top < 0.010:
            out.append(g)
            continue
        cand = np.isfinite(height) & (height > 0.65 * top) & (height < 1.35 * top) & ~blocked & ~taken
        k = 2 * reach_px + 1
        cand &= cv2.dilate(g.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
        _, lab = cv2.connectedComponents((cand | g).astype(np.uint8))
        keep = np.unique(lab[g])
        grown = np.isin(lab, keep[keep > 0])
        # 只补成片的，不补贴边的一两圈像素
        extra = cv2.morphologyEx((grown & ~g).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
        full = g | extra
        taken = taken | full
        out.append(cv2.morphologyEx(full.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0 if extra.any() else g)
    return out


def distance_to_outline(silhouettes: np.ndarray) -> np.ndarray:
    """每个像素到最近物体轮廓的距离（像素），轮廓内为 0。"""
    if not silhouettes.any():
        return np.full(silhouettes.shape, 1e6, dtype=np.float32)
    return cv2.distanceTransform((~silhouettes).astype(np.uint8), cv2.DIST_L2, 5)


def _points_at_height(view: CameraView, fit: BoardFit, u: np.ndarray, v: np.ndarray, h: np.ndarray) -> np.ndarray:
    """像素 (u, v) 的视线上、高出实测板面 h 的点，z 就是 h。"""
    ray = np.column_stack([(u - view.cx) / view.fx, (v - view.cy) / view.fy, np.ones(len(u))]) @ view.T_left_cam[:3, :3].T
    o = view.T_left_cam[:3, 3]
    t = (h + fit.c + fit.a * o[0] + fit.b * o[1] - o[2]) / (ray[:, 2] - fit.a * ray[:, 0] - fit.b * ray[:, 1])
    p = o + t[:, None] * ray
    p[:, 2] = h
    return p


def hidden_continuation(
    view: CameraView, fit: BoardFit, height: np.ndarray, mask: np.ndarray, blocked: np.ndarray,
    other: CameraView | None = None, other_fit: BoardFit | None = None, reach_px: int = 30,
) -> np.ndarray:
    """物体被手臂挡住、或者伸出画面的那一侧，假设它以同样高度继续延伸 reach_px 像素（约 35mm），返回这些假想点 (N, 3)。

    看不到不等于没有：抓取时手指不能落在这里，也不能把遮挡边界当成物体边缘去夹。
    另一台相机能看穿的地方（确实是空的）会去掉。
    """
    pad = lambda a, v: np.pad(a, reach_px, constant_values=v)       # noqa: E731  画面外也算挡住
    mask, blocked, height = pad(mask, False), pad(blocked, True), pad(height, np.nan)
    view = dataclasses.replace(view, cx=view.cx + reach_px, cy=view.cy + reach_px)
    edge = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if (edge & blocked).sum() < 8:
        return np.zeros((0, 3), dtype=np.float64)
    # 从物体与遮挡区的交界处往遮挡区里延伸；高度取最近的可见像素
    src = mask & ~blocked & np.isfinite(height) & (cv2.dilate((edge & blocked).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    if src.sum() < 5:
        return np.zeros((0, 3), dtype=np.float64)
    dist, lab = cv2.distanceTransformWithLabels((~src).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    lut = np.zeros(int(lab.max()) + 1, dtype=np.float32)
    lut[lab[src]] = np.maximum(height[src], 0.0)
    smooth = cv2.blur(np.where(src, height, 0.0).astype(np.float32), (9, 9)) / np.maximum(cv2.blur(src.astype(np.float32), (9, 9)), 1e-3)
    lut[lab[src]] = np.maximum(lut[lab[src]], smooth[src])
    v, u = np.nonzero(blocked & (dist <= reach_px))
    p = _points_at_height(view, fit, u, v, lut[lab[v, u]].astype(np.float64))
    if other is not None and other_fit is not None and len(p):
        q = p.copy()
        q[:, 2] += other_fit.a * p[:, 0] + other_fit.b * p[:, 1] + other_fit.c     # 回到那台相机自己的读数
        cam = (q - other.T_left_cam[:3, 3]) @ other.T_left_cam[:3, :3]
        uv = np.round(other.project(q)).astype(np.int32)
        H, W = other.depth_m.shape
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        seen = np.zeros(len(p), dtype=bool)
        seen[ok] = other.depth_m[uv[ok, 1], uv[ok, 0]] > cam[ok, 2] + 0.015
        p = p[~seen]
    return p


# D435 的边缘有两种样子（真实照片上逐个物体量过）：高度差 4~5 cm 以内，抹成约 ±6 像素的斜坡；再高的物体边缘是陡的，
# 但会往外胖一圈（画面里往上 2~3 像素、往左 2~7 像素）。彩色照片里的轮廓两种情况下都是准的。
DEPTH_BLUR_PX = 5.0      # 斜坡相当于这么大 sigma 的模糊
FAT_EDGE_PX = 9          # 胖出来的一圈最多这么宽


def _blur(x: np.ndarray, sigma: float = DEPTH_BLUR_PX) -> np.ndarray:
    return cv2.GaussianBlur(x.astype(np.float32), (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)


def background_height(view: CameraView, cfg: BenchConfig, height: np.ndarray, masks: list[np.ndarray], blocked: np.ndarray) -> np.ndarray:
    """(H, W) 一个物体轮廓外紧挨着的地方有多高：板面上是 0，别的物体上是它的高度，板外取附近实际量到的高度（桌面比板面低约 4 cm）。"""
    board = polygon_mask(height.shape, roi_polygon(view, cfg, 0.0))
    objects = np.logical_or.reduce(masks) if masks else np.zeros(height.shape, dtype=bool)
    covered = objects | blocked
    grow = lambda m, k: cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0      # noqa: E731
    known = np.isfinite(height) & ~grow(board, 13) & ~grow(covered, 27)
    out = np.zeros(height.shape, dtype=np.float32)
    if known.any():
        _, lab = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(int(lab.max()) + 1, dtype=np.float32)
        lut[lab[known]] = height[known]
        out = np.where(board, 0.0, lut[lab]).astype(np.float32)
    own = objects & np.isfinite(height)
    out[own] = height[own]
    return out


def _slope(h: np.ndarray, weight: np.ndarray, sigma: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """轮廓内每个像素附近按平面拟合的坡度（米/像素），不受轮廓外的影响。"""
    yy, xx = np.mgrid[0 : h.shape[0], 0 : h.shape[1]].astype(np.float32)
    xx, yy = xx - h.shape[1] / 2, yy - h.shape[0] / 2
    n = np.maximum(_blur(weight, sigma), 1e-4)
    mean = lambda v: _blur(v * weight, sigma) / n               # noqa: E731
    mx, my, mh = mean(xx), mean(yy), mean(h)
    cxx, cyy, cxy = mean(xx * xx) - mx * mx + 0.8, mean(yy * yy) - my * my + 0.8, mean(xx * yy) - mx * my
    cxh, cyh = mean(xx * h) - mx * mh, mean(yy * h) - my * mh
    det = cxx * cyy - cxy * cxy
    return (cyy * cxh - cxy * cyh) / det, (cxx * cyh - cxy * cxh) / det


def _near_steep_edge(height: np.ndarray, mask: np.ndarray, reach_px: int = 10) -> np.ndarray:
    """(H, W) 0~1：离陡边有多近。1 = 紧挨着，这里没有模糊，量到的高度就是对的。"""
    h = np.nan_to_num(height).astype(np.float32)
    span = lambda k: cv2.dilate(h, np.ones((k, k), np.uint8)) - cv2.erode(h, np.ones((k, k), np.uint8))      # noqa: E731
    k = 2 * FAT_EDGE_PX + 1
    beside = (cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) & (cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0)
    whole = span(k)
    steep = beside & (whole > 0.025) & (span(3) > 0.5 * whole)       # 模糊的边 3 个像素里最多变 2 成
    if steep.sum() < 5:
        return np.zeros(height.shape, dtype=np.float32)
    dist = cv2.distanceTransform((~steep).astype(np.uint8), cv2.DIST_L2, 5)
    return np.clip(1.0 - (dist - reach_px) / 4.0, 0.0, 1.0).astype(np.float32)


def true_height(height: np.ndarray, mask: np.ndarray, ground: np.ndarray, holes: np.ndarray | None = None, rounds: int = 3) -> np.ndarray:
    """还原 D435 的边缘模糊，返回轮廓内的真实高度图（轮廓外、没有深度的地方为 0）。

    竖直侧壁会被看成圆角，细高的部分被压低，而视线是斜的：高度压低几厘米，水平位置就往相机背面偏几厘米。
    测得的高度 = 物体高度 × 模糊后的轮廓占比 + 背后高度 × 其余部分，先按这个还原；
    边缘处物体自己也是斜的，模糊会把斜坡内侧的高度带到边上，再按坡度修正几遍（贴着板面处的偏差从 7 mm 降到 2 mm）。
    ground: 背后的高度，见 background_height。holes: 被手臂挡住的部分，不算真正的边缘。
    """
    out = np.zeros(height.shape, dtype=np.float32)
    m = mask & np.isfinite(height)
    if not m.any():
        return out
    v, u = np.nonzero(m)
    box = (slice(max(0, v.min() - 30), v.max() + 31), slice(max(0, u.min() - 30), u.max() + 31))
    m = m[box]
    fat = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8), anchor=(0, 0)) > 0       # 模糊的中心比轮廓偏左上 1~2 像素
    solid = fat if holes is None else fat | holes[box]
    w = _blur(solid)
    y = np.nan_to_num(height[box]) - _blur(np.where(solid, 0.0, ground[box]))
    # 最高不超过中间量得准的部分，边缘放大得再多也不会冒尖
    inner = m & (w >= 0.9 * w[m].max())
    cap = max(1.05 * float(np.percentile((y / np.maximum(w, 0.25))[inner], 98)), 0.002)
    limit = lambda h: np.where(m, np.clip(h, 0.0, cap), 0.0).astype(np.float32)      # noqa: E731

    h = limit(y / np.maximum(w, 0.25))
    wx, wy = (cv2.Sobel(w, cv2.CV_32F, dx, 1 - dx, ksize=3) / 8.0 for dx in (1, 0))
    for _ in range(rounds):
        gx, gy = _slope(h, m.astype(np.float32))
        h = limit((y - DEPTH_BLUR_PX**2 * (wx * gx + wy * gy)) / np.maximum(w, 0.25))
    steep = _near_steep_edge(height[box], m)
    out[box] = np.where(m, steep * np.maximum(np.nan_to_num(height[box]), 0.0) + (1.0 - steep) * h, 0.0)
    return out


def surface_points(
    view: CameraView, fit: BoardFit, height: np.ndarray, mask: np.ndarray, ground: np.ndarray, holes: np.ndarray | None = None
) -> np.ndarray:
    """轮廓内的表面点 (N, 3)：用还原后的高度，沿相机视线重新求交，水平位置也随之修正。"""
    m = mask & np.isfinite(height)
    v, u = np.nonzero(m)
    if not len(v):
        return np.zeros((0, 3), dtype=np.float64)
    return _points_at_height(view, fit, u, v, true_height(height, mask, ground, holes)[m].astype(np.float64))


def clean_height(height: np.ndarray, masks: list[np.ndarray], ground: np.ndarray, blocked: np.ndarray) -> np.ndarray:
    """按轮廓清理过的高度图：轮廓内还原边缘模糊，轮廓外 25 像素内的拖影、紧贴轮廓的一圈"胖边"归零。"""
    out = height.copy()
    if not masks:
        return out
    inside = np.logical_or.reduce(masks)
    peak = cv2.dilate(np.where(inside & np.isfinite(height), height, 0.0).astype(np.float32), np.ones((51, 51), np.uint8))
    outside = ~inside & np.isfinite(height) & (peak > 0.004)
    halo = outside & (height < 0.65 * peak)
    # 和物体一样高、但只有窄窄一圈的是胖边；成片的才是旁边真有东西
    high = (outside & ~halo).astype(np.uint8)
    disc = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))      # noqa: E731
    solid = cv2.dilate(cv2.morphologyEx(high, cv2.MORPH_OPEN, disc(FAT_EDGE_PX // 2 + 1)), disc(2)) > 0
    halo |= (high > 0) & ~solid & (cv2.dilate(inside.astype(np.uint8), disc(FAT_EDGE_PX)) > 0)
    out[halo] = ground[halo]
    for m in masks:
        sel = m & np.isfinite(height)
        out[sel] = true_height(height, m, ground, blocked)[sel]
    return out


class SeenSpace:
    """空间里的某一点有没有被相机看到是空的。被物体、手臂挡住的地方一律算未知。"""

    def __init__(self) -> None:
        self.views: list[tuple[CameraView, BoardFit, np.ndarray, float]] = []

    def add(self, view: CameraView, fit: BoardFit, depth: np.ndarray, margin_m: float) -> None:
        self.views.append((view, fit, depth, margin_m))

    def add_from_height(self, view: CameraView, fit: BoardFit, height: np.ndarray, blocked: np.ndarray, cfg: BenchConfig, margin_m: float) -> None:
        """由清理过的高度图反算深度（板面范围外仍用原始深度）。"""
        H, W = height.shape
        vv, uu = np.mgrid[0:H, 0:W]
        ray = np.stack([(uu - view.cx) / view.fx, (vv - view.cy) / view.fy, np.ones((H, W))], axis=-1) @ view.T_left_cam[:3, :3].T
        o = view.T_left_cam[:3, 3]
        t = (np.nan_to_num(height) + fit.c + fit.a * o[0] + fit.b * o[1] - o[2]) / (ray[..., 2] - fit.a * ray[..., 0] - fit.b * ray[..., 1])
        p = (o + t[..., None] * ray).reshape(-1, 3)
        zone = in_board(p, cfg, 0.03).reshape(H, W) & (t > 0) & np.isfinite(height)
        depth = np.where(zone, t, view.depth_m)
        self.add(view, fit, np.where(blocked, np.nan, depth), margin_m)

    def cleared(self, name: str, mask: np.ndarray) -> "SeenSpace":
        """mask 里的物体拿走以后：在 name 这台相机里，那些像素看到的就是板面。"""
        out = SeenSpace()
        for view, fit, depth, margin in self.views:
            if view.name == name:
                v, u = np.nonzero(mask)
                ray = np.column_stack([(u - view.cx) / view.fx, (v - view.cy) / view.fy, np.ones(len(u))]) @ view.T_left_cam[:3, :3].T
                o, depth = view.T_left_cam[:3, 3], depth.copy()
                depth[v, u] = (fit.c + fit.a * o[0] + fit.b * o[1] - o[2]) / (ray[:, 2] - fit.a * ray[:, 0] - fit.b * ray[:, 1])
            out.views.append((view, fit, depth, margin))
        return out

    def moved(self, T: np.ndarray) -> "SeenSpace":
        """木板坐标系变了以后（T: 旧的 → 新的），换到新的坐标系里。"""
        out = SeenSpace()
        out.views = [(dataclasses.replace(view, T_left_cam=T @ view.T_left_cam), fit, depth, margin) for view, fit, depth, margin in self.views]
        return out

    def unknown(self, pts: np.ndarray) -> np.ndarray:
        free = np.zeros(len(pts), dtype=bool)
        for view, fit, depth, margin in self.views:
            q = np.asarray(pts, dtype=np.float64).copy()
            q[:, 2] += fit.a * q[:, 0] + fit.b * q[:, 1] + fit.c   # 换回这台相机自己的读数
            cam = (q - view.T_left_cam[:3, 3]) @ view.T_left_cam[:3, :3]
            z = np.maximum(cam[:, 2], 1e-3)
            u = np.round(cam[:, 0] / z * view.fx + view.cx).astype(np.int32)
            v = np.round(cam[:, 1] / z * view.fy + view.cy).astype(np.int32)
            ok = (cam[:, 2] > 0.05) & (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
            idx = np.flatnonzero(ok)
            free[idx] |= depth[v[idx], u[idx]] > cam[idx, 2] - margin
        return ~free

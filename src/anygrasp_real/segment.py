"""木板平面校准 + SAM 撒点分割：不依赖类别、也不只依赖深度，把木板上任意物体的轮廓分出来。

这里的点和相机位姿全部在木板坐标系里（z=0 是木板上表面，见 BenchConfig.T_left_board）。
"""

from __future__ import annotations

import dataclasses
import gc

import cv2
import numpy as np

from .cameras import CameraView
from .config import BenchConfig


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


def board_visibility(view: CameraView, cfg: BenchConfig, blocked: np.ndarray) -> tuple[float, float]:
    """返回 (画面内没被手臂挡住的板面比例, 这部分里有深度的比例)。"""
    roi = polygon_mask(view.depth_m.shape, roi_polygon(view, cfg, 0.0))
    free = roi & ~blocked
    n = int(free.sum())
    return n / max(1, int(roi.sum())), float(np.isfinite(view.depth_m[free]).mean()) if n else 0.0


def sam_board_masks(view: CameraView, cfg: BenchConfig, blocked: np.ndarray, step_px: int = 11) -> list[np.ndarray]:
    """在木板范围内均匀撒点提示 SAM，返回去重后的 (H, W) 轮廓（含物体的各个部分，已去掉手臂和木板边框）。"""
    import torch
    from PIL import Image
    from transformers import SamModel, SamProcessor

    H, W = view.depth_m.shape
    base, raised = roi_polygon(view, cfg, 0.0), roi_polygon(view, cfg, 0.12)
    hull = polygon_mask((H, W), base, raised)   # 高物体的顶部会伸出板面轮廓
    inner = cv2.erode(polygon_mask((H, W), base).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    vs, us = np.nonzero(hull)
    y0, y1, x0, x1 = max(0, vs.min() - 12), min(H, vs.max() + 13), max(0, us.min() - 12), min(W, us.max() + 13)
    grid = [(x, y) for y in range(y0 + step_px // 2, y1, step_px) for x in range(x0 + step_px // 2, x1, step_px)
            if hull[y, x] and not blocked[y, x]]
    if not grid:
        return []

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = SamProcessor.from_pretrained("facebook/sam-vit-base", local_files_only=True)
    model = SamModel.from_pretrained("facebook/sam-vit-base", local_files_only=True).to(device).eval()
    try:
        crop = view.rgb[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        enc = processor(Image.fromarray(crop), return_tensors="pt").to(device)
        rh, rw = (int(v) for v in enc["reshaped_input_sizes"][0])
        pts = torch.tensor([[(x - x0) * rw / cw, (y - y0) * rh / ch] for x, y in grid], dtype=torch.float32, device=device)
        found: list[tuple[float, np.ndarray]] = []
        with torch.inference_mode():
            emb = model.get_image_embeddings(enc["pixel_values"])
            for i in range(0, len(pts), 64):
                p = pts[i : i + 64][None, :, None, :]
                out = model(
                    image_embeddings=emb,
                    input_points=p,
                    input_labels=torch.ones(p.shape[:3], dtype=torch.long, device=device),
                    multimask_output=True,
                )
                logit, iou = out.pred_masks[0].flatten(0, 1), out.iou_scores[0].flatten()
                # 稳定度：阈值上下浮动时轮廓基本不变，才是真正的边界
                stable = (logit > 1).flatten(1).sum(1).float() / (logit > -1).flatten(1).sum(1).clamp(min=1).float()
                keep = (iou > 0.86) & (stable > 0.88)
                if not keep.any():
                    continue
                # 低分辨率输出是 1024 方图的 1/4：裁掉补边后直接放大到原图，省显存
                low = logit[keep][None, :, : -(-rh // 4), : -(-rw // 4)]
                up = torch.nn.functional.interpolate(low, (ch, cw), mode="bilinear", align_corners=False)[0] > 0
                found += [(float(q), m) for q, m in zip(iou[keep].cpu(), up.cpu().numpy())]
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    found.sort(key=lambda t: -t[0])
    roi_area, out_masks = int(polygon_mask((H, W), base).sum()), []
    small: list[np.ndarray] = []
    for _, m in found:
        area = int(m.sum())
        if area < 50 or area > 0.6 * roi_area:
            continue
        if any((m & n).sum() / max(1, (m | n).sum()) > 0.75 for n in small):
            continue
        full = np.zeros((H, W), dtype=bool)
        full[y0:y1, x0:x1] = m
        # 手臂、木板边框和螺丝不是物体
        if (full & blocked).sum() > 0.25 * area or (full & hull).sum() < 0.7 * area or (full & inner).sum() < 0.3 * area:
            continue
        small.append(m)
        out_masks.append(full)
    return out_masks


def group_parts(masks: list[np.ndarray], height: np.ndarray, thin_m: float = 0.010) -> list[np.ndarray]:
    """把同一物体的各部分并成一个轮廓：互相包含的、高度连续相接的，以及贴在主体旁的薄片（支架、把手、线）。

    height: (H, W) 高出板面的高度（米），没有深度处为 NaN。
    """
    n = len(masks)
    if n == 0:
        return []
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    area = [int(m.sum()) for m in masks]
    tall = []
    for m in masks:
        h = height[m]
        h = h[np.isfinite(h)]
        tall.append(float(np.percentile(h, 90)) if len(h) >= 10 else 0.0)
    ring = [cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for m in masks]
    thin_links: dict[int, tuple[int, int]] = {}
    for i in range(n):
        for j in range(i + 1, n):
            inter = int((masks[i] & masks[j]).sum())
            if inter >= 0.6 * min(area[i], area[j]):
                parent[find(i)] = find(j)
                continue
            touch = (ring[i] & masks[j]) | (ring[j] & masks[i])
            if int(touch.sum()) < 8:
                continue
            low, high = (i, j) if tall[i] < tall[j] else (j, i)
            if tall[low] < thin_m:
                # 薄片只归到接触最长的那一个主体；比主体还大的薄片是垫在下面的纸或垫子，不并
                if tall[high] >= thin_m and area[low] <= 1.5 * area[high] and touch.sum() > thin_links.get(low, (0, 0))[1]:
                    thin_links[low] = (high, int(touch.sum()))
                continue
            # 两块都有高度：接缝两侧高度连续才算同一物体
            hi, hj = height[touch & masks[i]], height[touch & masks[j]]
            hi, hj = hi[np.isfinite(hi)], hj[np.isfinite(hj)]
            if len(hi) >= 3 and len(hj) >= 3 and abs(float(np.median(hi)) - float(np.median(hj))) < 0.012:
                parent[find(i)] = find(j)
    # 中间隔着一条黑带/反光带的同一物体：缝很窄，且缝里也是高的（或正好测不到深度）
    wide = [cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0 for m in masks]
    covered = np.logical_or.reduce(masks)
    for i in range(n):
        for j in range(i + 1, n):
            if find(i) == find(j) or min(tall[i], tall[j]) < thin_m or abs(tall[i] - tall[j]) > 0.015:
                continue
            gap = wide[i] & wide[j] & ~covered
            if int(gap.sum()) < 25:
                continue
            h = height[gap]
            if (~np.isfinite(h) | (h > 0.5 * min(tall[i], tall[j]))).mean() > 0.7:
                parent[find(i)] = find(j)
    for low, (high, _) in thin_links.items():
        if tall[find(low)] < thin_m:
            parent[find(low)] = find(high)
    groups: dict[int, np.ndarray] = {}
    for i in range(n):
        r = find(i)
        groups[r] = groups[r] | masks[i] if r in groups else masks[i].copy()
    return sorted(groups.values(), key=lambda m: -int(m.sum()))


def contrast(view: CameraView, mask: np.ndarray, exclude: np.ndarray) -> float:
    """轮廓内外的平均颜色差（Lab 距离）：没有高度的轮廓要靠它和木纹区分开。"""
    m = mask.astype(np.uint8)
    ring = (cv2.dilate(m, np.ones((19, 19), np.uint8)) > 0) & ~(cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0) & ~exclude
    if ring.sum() < 30:
        return 0.0
    lab = cv2.cvtColor(view.rgb_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    return float(np.linalg.norm(np.median(lab[mask], axis=0) - np.median(lab[ring], axis=0)))


def drop_flat_noise(view: CameraView, cfg: BenchConfig, masks: list[np.ndarray], height: np.ndarray, blocked: np.ndarray) -> list[np.ndarray]:
    """去掉不是物体的平片：颜色和周围木板差不多的是木纹（实测色差 2.5，真正的薄零件 7 以上），贴着木板边的是边框。"""
    if not masks:
        return masks
    (x0, x1), (y0, y1) = cfg.board["x_range_m"], cfg.board["y_range_m"]
    e = 0.02
    corners = np.array([[x0 + e, y0 + e, 0], [x1 - e, y0 + e, 0], [x1 - e, y1 - e, 0], [x0 + e, y1 - e, 0]])
    inside = polygon_mask(height.shape, np.round(view.project(corners)).astype(np.int32))
    every, out = np.logical_or.reduce(masks), []
    for m in masks:
        h = height[m]
        h = h[np.isfinite(h)]
        flat = len(h) < 10 or float(np.percentile(h, 90)) < 0.005
        if flat and ((m & inside).sum() < 0.4 * m.sum() or contrast(view, m, blocked | (every & ~m)) < 4.0):
            continue
        out.append(m)
    return out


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


def height_cells(pts: np.ndarray, origin: np.ndarray, cell: float, shape: tuple[int, int]) -> np.ndarray:
    """俯视网格里每格的高度：取第 80 百分位，不被单个飞点抬高，也不被边缘混合像素拉低。没有点的格子为 0。"""
    ij = np.floor((pts[:, :2] - origin) / cell).astype(int)
    good = np.all((ij >= 0) & (ij < np.array(shape)), axis=1)
    flat, z = ij[good, 0] * shape[1] + ij[good, 1], pts[good, 2]
    order = np.lexsort((z, flat))
    cells, start, count = np.unique(flat[order], return_index=True, return_counts=True)
    H = np.zeros(shape[0] * shape[1], dtype=np.float32)
    H[cells] = z[order][start + np.minimum(count - 1, (0.8 * count).astype(int))]
    return H.reshape(shape)


def far_side(pts: np.ndarray, eye_xy: np.ndarray, space: SeenSpace, *, mirror: bool = True, cell: float = 0.003) -> np.ndarray:
    """把物体背对相机、看不到的那一面补上大致的形状，返回假想点 (M, 3)：手指不能碰，也不算夹得住的面。

    两台相机在物体的同一侧，上窄下宽的东西（瓶子、立着的螺丝刀）背面被自己挡住，不补的话手指会直接落在它身上。
    逐层补两样：这一层截面的凸包；绕竖直中心轴翻到背面的前半边（中心取顶部的中心，左右对得上才翻）。
    相机确认是空的地方不补。
    """
    none = np.zeros((0, 3), dtype=np.float64)
    if len(pts) < 30:
        return none
    lo = np.percentile(pts[:, :2], 0.5, axis=0) - 0.06
    shape = tuple(np.ceil((np.percentile(pts[:, :2], 99.5, axis=0) + 0.06 - lo) / cell).astype(int))
    H = height_cells(pts, lo, cell, shape)
    H = np.where(H > 0, H, cv2.morphologyEx(H, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    if not (H > 0).any():
        return none
    top = float(np.percentile(H[H > 0], 97))
    if top < 0.015:
        return none
    away = np.median(pts[:, :2], axis=0) - eye_xy
    away /= max(float(np.linalg.norm(away)), 1e-6)
    side = np.array([-away[1], away[0]])
    peak = np.argwhere(H > 0.88 * top) + 0.5
    mid = lambda ij, axis, q: float(np.mean(np.percentile(ij @ axis, q)))      # noqa: E731
    centre = mid(peak, away, (2, 98)) * away + mid(peak, side, (2, 98)) * side
    out = np.zeros(shape, dtype=np.float32)
    for z in np.arange(0.5, 14.0) / 14.0 * top:
        ij = np.argwhere(H > z)
        if len(ij) < 8:
            continue
        add = np.zeros(shape, dtype=np.uint8)
        cv2.fillConvexPoly(add, cv2.convexHull(ij[:, ::-1].astype(np.int32)), 1)
        if mirror:
            b = np.percentile((ij + 0.5) @ side, (1, 99))
            if abs(float(centre @ side) - b.mean()) < 0.12 * (b[1] - b[0]) + 0.7:
                k = np.floor(2.0 * centre - (ij + 0.5)).astype(int)
                k = k[np.all((k >= 0) & (k < np.array(shape)), axis=1)]
                back = np.zeros(shape, dtype=np.uint8)
                back[k[:, 0], k[:, 1]] = 1
                add |= cv2.morphologyEx(back, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        k = np.argwhere((add > 0) & (H <= z))
        if len(k):
            p = np.column_stack([lo + (k + 0.5) * cell, np.full(len(k), z)])
            k = k[space.unknown(p)]
            out[k[:, 0], k[:, 1]] = z + 0.5 / 14.0 * top
    k = np.argwhere(out > 0)
    return np.column_stack([lo + (k + 0.5) * cell, out[k[:, 0], k[:, 1]]]) if len(k) else none

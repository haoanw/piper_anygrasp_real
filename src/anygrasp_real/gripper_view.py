"""伸下去之前看一眼：照片里的夹爪，和按关节角算出来的位置差多少。

手臂和相机的标定总有几毫米误差，螺丝松了、相机被碰了还会变。夹爪停在物体上方时，把夹爪模型的轮廓对到两台相机照片里的边缘上
（黑色夹爪、浅色木板，边缘很清楚），量出差多少，伸下去时补掉。两台相机装得近，沿视线方向量不准，那个方向基本不补。
"""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .cameras import CameraView
from .collision import COLLISION_DIR, FINGER_ORIGIN_Z, _read_obj, _spread
from .config import BenchConfig
from .kinematics import PiperKinematics

PRIOR_M = np.array([0.004, 0.004, 0.003])          # 标定误差大概这么大；看不清的方向就按没有误差算
FAT_PX = 1.0               # 照片里的轮廓会整体胀一点或缩一点（虚焦、阴影），大概这么多；每台相机当一个未知数一起估计
WORTH = 20.0               # 轮廓点彼此不独立，一台相机最多当这么多个独立的点
MIN_POINTS = 80            # 至少对上这么多个轮廓点才算数
MAX_MISS_PX = 1.3          # 对好以后轮廓和边缘还差这么多，说明没对准
MAX_SHIFT_M = np.array([0.012, 0.012, 0.007])      # 差得比这还多，就不是正常的标定误差了；高度方向更严，往下补多了会顶到木板
COVER_PX = 5               # 手腕相机挡住的地方，连同它的边缘，都不拿来对
STEPS = [14, 11, 9, 7, 6, 5, 5, 5]                 # 每一轮在轮廓两边找多远（像素）


@dataclasses.dataclass
class Seen:
    shift: np.ndarray          # 实际位置 − 计算位置（left_base，米）
    sd: np.ndarray             # 三个方向的标准差
    miss_px: float             # 贴好以后，轮廓和边缘还差多少
    points: int
    fit: float                 # 看得见的轮廓有多少贴在边缘上，1 是全部贴紧

    @property
    def clear(self) -> bool:
        """轮廓对准了没有。"""
        return self.points >= MIN_POINTS and self.miss_px <= MAX_MISS_PX

    @property
    def normal(self) -> bool:
        """差的这点距离像不像正常的标定误差。"""
        return bool((np.abs(self.shift) <= MAX_SHIFT_M).all())


def _parts() -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """link6 坐标系里的两指和掌体：(顶点, 三角面, 表面采样点, 开度每增加 1 m 往哪移多少)，手指在开度 0 的位置。"""
    stand, flip = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]]), np.diag([-1.0, -1.0, 1.0])
    out = []
    for name, rot, finger in (("link8", flip @ stand, True), ("link7", stand, True), ("gripper_base_v100", np.eye(3), False)):
        path = COLLISION_DIR / f"{name}_acd.obj"
        v, f = _read_obj(path)
        off = np.array([0, 0, FINGER_ORIGIN_Z]) if finger else np.zeros(3)
        out.append((v @ rot.T + off, f, np.vstack([v, _spread(path, 30000, 1)]) @ rot.T + off, rot @ np.array([0, 0, 0.5]) if finger else np.zeros(3)))
    return out


class GripperView:
    def __init__(self, cfg: BenchConfig, kin: PiperKinematics, wrist_camera: np.ndarray) -> None:
        """wrist_camera: 手腕相机表面的点（link6 坐标系），它和插头会挡住一部分夹爪轮廓。"""
        self.cfg, self.kin, self.parts = cfg, kin, _parts()
        plug = wrist_camera[np.abs(wrist_camera[:, 1]) > 0.8 * np.abs(wrist_camera[:, 1]).max()]
        self.cover = np.vstack([wrist_camera, plug + np.sign(plug) * [0.0, 0.022, 0.0]])

    def _outline(self, view: CameraView, T: np.ndarray, opening_m: float) -> tuple[np.ndarray, np.ndarray]:
        """夹爪模型在这台相机里的外轮廓，去掉手腕相机挡住的部分。返回 (轮廓点对应的 3D 点, 图上朝外的方向)。"""
        H, W = view.rgb_bgr.shape[:2]
        mask, pts = np.zeros((H, W), np.uint8), []
        for v, f, s, move in self.parts:
            tris = np.round(view.project((v + move * opening_m) @ T[:3, :3].T + T[:3, 3])[f] * 8)
            for tri in tris[(np.abs(tris) < 32000).all((1, 2))].astype(np.int32):
                cv2.fillConvexPoly(mask, tri, 1, shift=3)
            pts.append((s + move * opening_m) @ T[:3, :3].T + T[:3, 3])
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        p = np.concatenate([c[::3, 0] for c in contours if len(c) > 40] or [np.zeros((0, 2), int)]).astype(np.float64)
        p = p[(p[:, 0] > 2) & (p[:, 0] < W - 3) & (p[:, 1] > 2) & (p[:, 1] < H - 3)]
        cover = cv2.convexHull(view.project(self.cover @ T[:3, :3].T + T[:3, 3]).astype(np.float32))
        p = p[np.array([cv2.pointPolygonTest(cover, (float(x), float(y)), True) < -COVER_PX for x, y in p], dtype=bool)]
        if not len(p):
            return np.zeros((0, 3)), np.zeros((0, 2))
        soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3.0)
        i, j = p[:, 1].astype(int), p[:, 0].astype(int)
        n = -np.column_stack([cv2.Sobel(soft, cv2.CV_32F, 1, 0)[i, j], cv2.Sobel(soft, cv2.CV_32F, 0, 1)[i, j]]).astype(np.float64)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        world = np.vstack(pts)
        d, near = cKDTree(view.project(world)).query(p)
        return world[near[d < 2.5]], n[d < 2.5]

    @staticmethod
    def _images(view: CameraView, before: CameraView | None) -> np.ndarray:
        """(灰度, 和 before 相比变了多少)，都轻微平滑过。before: 手伸过来之前同一台相机的照片。"""
        soft = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.0)          # noqa: E731
        gray = soft(cv2.cvtColor(view.rgb_bgr, cv2.COLOR_BGR2GRAY))
        if before is None or before.rgb_bgr.shape != view.rgb_bgr.shape:
            return np.dstack([gray, np.full_like(gray, np.nan)])
        now, old = view.rgb_bgr.astype(np.float32), before.rgb_bgr.astype(np.float32)
        fair = (old.min(2) > 40) & (old.max(2) < 230) & (now.max(2) < 230)
        gain = float(np.median((now[fair] + 1.0).mean(1) / (old[fair] + 1.0).mean(1))) if fair.any() else 1.0          # 自动曝光会整体变亮变暗
        return np.dstack([gray, soft(np.abs(now - old * gain).max(2))])

    @staticmethod
    def _to_edge(image: np.ndarray, uv: np.ndarray, n: np.ndarray, reach: int) -> tuple[np.ndarray, np.ndarray]:
        """每个轮廓点沿法向往内外各找 reach 像素，取最像"里暗外亮"的边缘。返回 (离边缘多远, 找到没有)。

        有手伸过来之前的照片时，还要求里面变了、外面没变，这样不会认错成旁边物体的边缘。
        """
        t = np.arange(-reach - 2, reach + 2.01, 0.5)
        at = (uv[:, None] + t[None, :, None] * n[:, None]).astype(np.float32)
        gray, new = np.moveaxis(cv2.remap(image, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), 2, 0)
        step, inner, t = gray[:, 6:] - gray[:, :-6], gray[:, :-6], t[3:-3]          # 外侧 1.5 像素减内侧 1.5 像素
        fresh = np.isnan(new[:, 6:]) | ((new[:, :-6] > 2.0 * new[:, 6:]) & (new[:, 6:] < 30.0))
        cost = np.where((step > 22) & (inner < 95) & fresh, step - 0.8 * np.abs(t), -np.inf)
        k = cost.argmax(1)
        inside = (uv > 8).all(1) & (uv < np.array(image.shape[1::-1]) - 9).all(1)
        return t[k], np.isfinite(cost.max(1)) & (np.abs(t[k]) <= reach) & inside

    def _settle(self, work: list, shift: np.ndarray, reaches: list[int]) -> tuple[np.ndarray, np.ndarray, float, int, float]:
        """从 shift 开始，一轮轮把轮廓贴到边缘上。返回 (偏移, 信息矩阵, 对准误差, 对上几个点, 贴合程度)。"""
        for reach in reaches:
            A, b, miss, points, fit, total = np.diag(1.0 / PRIOR_M**2), -shift / PRIOR_M**2, [0.0], 0, 0.0, 0
            for view, image, world, n in work:
                uv = view.project(world + shift)
                d, ok = self._to_edge(image, uv, n, reach)
                total += len(d)
                if ok.sum() < 12:
                    continue
                w, m, d, uv = world[ok] + shift, n[ok], d[ok], uv[ok]
                J = np.column_stack([((view.project(w + 1e-4 * e) - uv) * m).sum(1) / 1e-4 for e in np.eye(3)])
                off = d - np.median(d)
                like = 1.0 / (1.0 + (off / 1.2) ** 2)
                weight = min(1.0, WORTH / len(d)) * like
                Jw, mass = J.T @ weight, weight.sum() + 1.0 / FAT_PX**2                 # 消掉"整体胀缩"这个未知数
                A += (J * weight[:, None]).T @ J - np.outer(Jw, Jw) / mass
                b += J.T @ (weight * d) - Jw * (weight @ d) / mass
                miss.append(float(np.median(np.abs(off))))
                points += len(d)
                fit += float((like / (1.0 + (d / 3.0) ** 2)).sum())
            shift = shift + np.linalg.solve(A, b)
        return shift, A, max(miss), points, fit / max(total, 1)

    def look(self, views: dict[str, CameraView], q: np.ndarray, opening_m: float, before: dict[str, CameraView] | None = None) -> Seen | None:
        """views 的相机位姿要在 left_base 里；before 是手伸过来之前拍的。看不清时返回 None。"""
        T = self.kin.fk_link6(q)
        images = [self._images(v, (before or {}).get(name)) for name, v in views.items()]

        def outlines(at: np.ndarray) -> list:
            """手平移 at 以后，每台相机里的轮廓；3D 点减掉 at 再返回，和没平移时的算法统一。"""
            moved = T.copy()
            moved[:3, 3] += at
            got = [(v, im, *self._outline(v, moved, opening_m)) for v, im in zip(views.values(), images)]
            return [(v, im, w - at, n) for v, im, w, n in got if len(w) >= 12]

        work = outlines(np.zeros(3))
        if not work:
            return None
        # 从几个不同的位置开始贴，免得贴到旁边的边缘上去
        y, x = T[:3, 1], np.cross(T[:3, 1], [0.0, 0.0, 1.0])
        tries = [self._settle(work, s, STEPS) for s in (np.zeros(3), 0.006 * y, -0.006 * y, 0.006 * x, -0.006 * x)]
        best = max(tries, key=lambda r: r[4] - 0.02 * float(((r[0] / PRIOR_M) ** 2).sum()))[0]
        work = outlines(best) or work
        shift, A, miss, points, fit = self._settle(work, best, STEPS[-3:])
        return Seen(shift, np.sqrt(np.diag(np.linalg.inv(A))), miss, points, fit)

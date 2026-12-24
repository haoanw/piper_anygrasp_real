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


@dataclasses.dataclass
class Seen:
    shift: np.ndarray          # 实际位置 − 计算位置（left_base，米）
    sd: np.ndarray             # 三个方向的标准差
    miss_px: float
    points: int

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

    def _edges(self, view: CameraView, T: np.ndarray, opening_m: float, reach: int):
        """模型轮廓上的点往内外各找 reach 像素，取最像"里暗外亮"的边缘。返回 (轮廓点对应的 3D 点, 图上法向, 边缘在法向上的距离)。"""
        H, W = view.rgb_bgr.shape[:2]
        mask, pts = np.zeros((H, W), np.uint8), []
        for v, f, s, move in self.parts:
            for tri in np.round(view.project((v + move * opening_m) @ T[:3, :3].T + T[:3, 3])[f] * 8).astype(np.int32):
                if (np.abs(tri) < 32000).all():
                    cv2.fillConvexPoly(mask, tri, 1, shift=3)
            pts.append((s + move * opening_m) @ T[:3, :3].T + T[:3, 3])
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        p = np.concatenate([c[::3, 0] for c in contours if len(c) > 40] or [np.zeros((0, 2), int)]).astype(np.float64)
        p = p[(p[:, 0] > 8) & (p[:, 0] < W - 9) & (p[:, 1] > 8) & (p[:, 1] < H - 9)]
        cover = cv2.convexHull(view.project(self.cover @ T[:3, :3].T + T[:3, 3]).astype(np.float32))
        p = p[[cv2.pointPolygonTest(cover, (float(x), float(y)), True) < -COVER_PX for x, y in p]] if len(p) else p
        if len(p) < 20:
            return None
        soft = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 3.0)
        i, j = p[:, 1].astype(int), p[:, 0].astype(int)
        n = -np.column_stack([cv2.Sobel(soft, cv2.CV_32F, 1, 0)[i, j], cv2.Sobel(soft, cv2.CV_32F, 0, 1)[i, j]]).astype(np.float64)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        gray = cv2.GaussianBlur(cv2.cvtColor(view.rgb_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
        t = np.arange(-reach - 2, reach + 2.01, 0.5)
        at = (p[:, None] + t[None, :, None] * n[:, None]).astype(np.float32)
        val = cv2.remap(gray, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        step, inner, t = val[:, 6:] - val[:, :-6], val[:, :-6], t[3:-3]          # 外侧 1.5 像素减内侧 1.5 像素
        cost = np.where((step > 22) & (inner < 95), step - 0.8 * np.abs(t), -np.inf)
        k = cost.argmax(1)
        world = np.vstack(pts)
        d, near = cKDTree(view.project(world)).query(p)
        ok = np.isfinite(cost.max(1)) & (np.abs(t[k]) <= reach) & (d < 2.5)
        return world[near[ok]], n[ok], t[k][ok]

    def look(self, views: dict[str, CameraView], q: np.ndarray, opening_m: float, rounds: int = 12) -> Seen | None:
        """views 的相机位姿要在 left_base 里。看不清时返回 None。"""
        T, shift = self.kin.fk_link6(q), np.zeros(3)
        for r in range(rounds):
            A, b, miss, points = np.diag(1.0 / PRIOR_M**2), -shift / PRIOR_M**2, [], 0
            moved = T.copy()
            moved[:3, 3] += shift
            for view in views.values():
                got = self._edges(view, moved, opening_m, max(5, int(14 * 0.85**r)))
                if got is None or len(got[2]) < 20:
                    continue
                w, n, d = got
                uv = view.project(w)
                J = np.column_stack([((view.project(w + 1e-4 * e) - uv) * n).sum(1) / 1e-4 for e in np.eye(3)])
                weight = min(1.0, WORTH / len(d)) / (1.0 + ((d - np.median(d)) / 1.2) ** 2)
                Jw, m = J.T @ weight, weight.sum() + 1.0 / FAT_PX**2                    # 消掉"整体胀缩"这个未知数
                A += (J * weight[:, None]).T @ J - np.outer(Jw, Jw) / m
                b += J.T @ (weight * d) - Jw * (weight @ d) / m
                miss.append(float(np.median(np.abs(d - np.median(d)))))
                points += len(d)
            if not miss:
                return None
            shift = shift + np.linalg.solve(A, b)
        return Seen(shift, np.sqrt(np.diag(np.linalg.inv(A))), max(miss), points)

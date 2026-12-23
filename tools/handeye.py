"""用已有照片核对"相机-手臂"标定：把夹爪模型的轮廓对到照片里的夹爪边缘上，估计相机修正、关节零位误差和实际开度。

只读离线工具：输入是存好的快照（两台相机的照片 + 拍照时的关节角），不碰相机和机械臂。
"""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from anygrasp_real.cameras import CameraView
from anygrasp_real.collision import COLLISION_DIR, FINGER_ORIGIN_Z, _read_obj, _spread
from anygrasp_real.kinematics import PiperKinematics

STAND = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
FLIP = np.diag([-1.0, -1.0, 1.0])
BASE = np.array([0, 0, FINGER_ORIGIN_Z])


def _parts() -> dict:
    """link6 坐标系里的夹爪零件：(顶点, 三角面, 表面采样点, 每毫米开度的平移方向)。开度 0 的位置。"""
    out = {}
    for key, name, rot, shift in (("fl", "link8", FLIP @ STAND, 1), ("fr", "link7", STAND, 1), ("palm", "gripper_base_v100", np.eye(3), 0)):
        path = COLLISION_DIR / f"{name}_acd.obj"
        v, f = _read_obj(path)
        s = np.vstack([v, _spread(path, 30000, 1)])
        off = BASE if shift else np.zeros(3)
        move = rot @ np.array([0, 0, 0.5]) if shift else np.zeros(3)
        out[key] = (v @ rot.T + off, f, s @ rot.T + off, move)
    return out


@dataclasses.dataclass
class Shot:
    name: str
    q: np.ndarray            # 模型关节角（弧度）
    view: CameraView
    cam: int                 # 0 = cam_high, 1 = cam_low
    opening: float = 0.095


class HandEye:
    """参数 = [相机0修正 6, 相机1修正 6, 关节零位 6, 每个姿态的开度]。相机修正作用在 left_base 里（旋转绕木板中心）。"""

    PIVOT = np.array([0.295, 0.0, 0.015])

    def __init__(self, kin: PiperKinematics, shots: list[Shot]) -> None:
        self.kin, self.shots, self.parts = kin, shots, _parts()
        self.poses = sorted({s.name for s in shots})
        self.n = 18 + len(self.poses)

    def unpack(self, x: np.ndarray, s: Shot):
        c = x[6 * s.cam : 6 * s.cam + 6]
        return c, x[12:18], x[18 + self.poses.index(s.name)]

    def pixels(self, x: np.ndarray, s: Shot, local: np.ndarray, move: np.ndarray) -> np.ndarray:
        c, dq, op = self.unpack(x, s)
        T = self.kin.fk_link6(s.q + dq)
        w = (local + move * op) @ T[:3, :3].T + T[:3, 3]
        return self.project(c, s.view, w)

    def project(self, c: np.ndarray, view: CameraView, w: np.ndarray) -> np.ndarray:
        """c 把"相机以为的 left_base"修正到真正的 left_base，所以投影前先做逆变换。"""
        R = Rotation.from_rotvec(c[3:]).as_matrix()
        return view.project((w - c[:3] - self.PIVOT) @ R + self.PIVOT)

    def silhouette(self, x: np.ndarray, s: Shot, parts=("fl", "fr", "palm")) -> np.ndarray:
        H, W = s.view.depth_m.shape
        m = np.zeros((H, W), np.uint8)
        for k in parts:
            v, f, _, mv = self.parts[k]
            t = np.round(self.pixels(x, s, v, mv)[f] * 8).astype(np.int32)
            t = t[(np.abs(t) < 8 * 4000).all((1, 2))]
            for q in t:
                cv2.fillConvexPoly(m, q, 1, shift=3)
        return m

    def matches(self, x: np.ndarray, s: Shot, reach: int):
        """轮廓点 → 照片里最强的"内暗外亮"边缘。返回 (局部3D点, 位移方向, 法向, 沿法向距离)。"""
        m = self.silhouette(x, s)
        H, W = m.shape
        ct, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not ct:
            return None
        p = np.concatenate([c[::3, 0] for c in ct if len(c) > 40] or [np.zeros((0, 2), int)]).astype(np.float64)
        p = p[(p[:, 0] > 8) & (p[:, 0] < W - 9) & (p[:, 1] > 8) & (p[:, 1] < H - 9)]
        if len(p) < 20:
            return None
        b = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3.0)
        gx, gy = cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1)
        pi = p.astype(int)
        n = -np.column_stack([gx[pi[:, 1], pi[:, 0]], gy[pi[:, 1], pi[:, 0]]]).astype(np.float64)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        g = cv2.GaussianBlur(cv2.cvtColor(s.view.rgb_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0)
        t = np.arange(-reach - 2, reach + 2.01, 0.5)
        xy = p[:, None] + t[None, :, None] * n[:, None]
        val = cv2.remap(g, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        step = val[:, 6:] - val[:, :-6]                      # 外侧 1.5px 减内侧 1.5px
        tc = t[3:-3]
        inner = val[:, :-6]
        good = (step > 22) & (inner < 95)
        cost = np.where(good, step - 0.8 * np.abs(tc), -np.inf)
        k = cost.argmax(1)
        ok = np.isfinite(cost.max(1)) & (np.abs(tc[k]) <= reach)
        # 每个轮廓像素对应的 3D 点
        loc, mv, uv = [], [], []
        for key in ("fl", "fr", "palm"):
            _, _, sp, move = self.parts[key]
            loc.append(sp)
            mv.append(np.broadcast_to(move, sp.shape))
            uv.append(self.pixels(x, s, sp, move))
        loc, mv, uv = np.vstack(loc), np.vstack(mv), np.vstack(uv)
        d, i = cKDTree(uv).query(p)
        ok &= d < 2.5
        return loc[i[ok]], mv[i[ok]], n[ok], tc[k][ok], p[ok]

    def solve(self, x: np.ndarray, sigma: np.ndarray, prior: np.ndarray, *, iters: int = 14, reach0: int = 18, free: np.ndarray | None = None):
        free = np.ones(self.n, bool) if free is None else free
        eps = np.concatenate([np.tile([1e-4] * 3 + [1e-4] * 3, 2), np.full(6, 1e-4), np.full(len(self.poses), 1e-4)])
        for it in range(iters):
            reach = max(5, int(reach0 * 0.82**it))
            A, b = np.diag(1.0 / sigma**2), (prior - x) / sigma**2
            stats = {}
            for s in self.shots:
                r = self.matches(x, s, reach)
                if r is None or len(r[3]) < 20:
                    continue
                loc, mv, n, dist, _ = r
                uv0 = self._reproject(x, s, loc, mv)
                J = np.zeros((len(dist), self.n))
                for j in np.flatnonzero(free):
                    if j < 12 and j // 6 != s.cam or j >= 18 and j - 18 != self.poses.index(s.name):
                        continue
                    xx = x.copy()
                    xx[j] += eps[j]
                    J[:, j] = ((self._reproject(xx, s, loc, mv) - uv0) * n).sum(1) / eps[j]
                w = 1.0 / (1.0 + (dist / 1.5) ** 2) / 1.0**2
                w *= 60.0 / max(60.0, len(dist))             # 每张照片权重相当
                A += (J * w[:, None]).T @ J
                b += J.T @ (w * dist)
                stats[(s.name, s.cam)] = (len(dist), float(np.median(dist)), float(np.median(np.abs(dist))))
            f = np.flatnonzero(free)
            dx = np.zeros(self.n)
            dx[f] = np.linalg.solve(A[np.ix_(f, f)], b[f])
            x = x + dx
            if it > 6 and np.abs(dx).max() < 2e-5:
                break
        cov = np.zeros((self.n, self.n))
        cov[np.ix_(f, f)] = np.linalg.inv(A[np.ix_(f, f)])
        return x, stats, cov

    def _reproject(self, x: np.ndarray, s: Shot, loc: np.ndarray, mv: np.ndarray) -> np.ndarray:
        c, dq, op = self.unpack(x, s)
        T = self.kin.fk_link6(s.q + dq)
        return self.project(c, s.view, (loc + mv * op) @ T[:3, :3].T + T[:3, 3])

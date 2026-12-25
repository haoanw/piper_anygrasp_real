"""伸下去之前看一眼：照片里的夹爪，和按关节角算出来的位置差多少。

手臂和相机的标定总有几毫米误差，螺丝松了、相机被碰了还会变。夹爪停在物体上方时，把夹爪模型的轮廓对到两台相机照片里的边缘上
（黑色夹爪、浅色木板，边缘很清楚），量出差多少，伸下去时补掉。两台相机装得近，沿视线方向从照片里量不准（真机上一张和一张能差 8 mm），
那个方向用轻点木板量出来的（touch.py），量过以后就不听照片的。
"""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np
from scipy.spatial import cKDTree

from .cameras import CameraView
from .collision import COLLISION_DIR, FINGER_ORIGIN_Z, _read_obj, _spread
from .config import BenchConfig
from .kinematics import TIP_Z_M, PiperKinematics

PRIOR = np.array([0.004, 0.004, 0.003, 0.025])     # 标定误差大概这么大：平移（米）和绕竖直轴的转角（弧度）。看不清的方向就按没有误差算
FAT_PX = 1.0               # 照片里的轮廓会整体胀一点或缩一点（虚焦、阴影），大概这么多；每台相机当一个未知数一起估计
ALONG_M = 0.0015           # 沿视线方向平时偏多少量过以后，每次最多再差这么多
WORTH = 20.0               # 轮廓点彼此不独立，一台相机最多当这么多个独立的点
MIN_POINTS = 25            # 至少对上这么多个轮廓点才算数
MAX_MISS_PX = 1.3          # 对好以后轮廓和边缘还差这么多，说明没对准
MAX_SHIFT_M = np.array([0.020, 0.020, 0.012])      # 差得比这还多就不敢补了
USUAL_M = 0.010            # 标定误差一般不超过这么多
ODD_M = 0.008              # 平时偏多少量过以后，比平时多偏了这么多，多半是贴到了旁边东西的边缘上
COVER_PX = 5               # 手腕相机挡住的地方，连同它的边缘，都不拿来对
STEPS = [14, 11, 9, 7, 6, 5, 5, 5]                 # 每一轮在轮廓两边找多远（像素）


@dataclasses.dataclass
class Seen:
    """指尖的实际位置比计算的偏 shift，整只手绕过指尖的竖直轴多转了 yaw（left_base，米和弧度）。"""

    shift: np.ndarray
    yaw: float
    pivot: np.ndarray          # 计算的指尖位置
    sd: np.ndarray             # shift 三个方向和 yaw 的标准差
    miss_px: float             # 贴好以后，轮廓和边缘还差多少
    points: int
    fit: float                 # 看得见的轮廓有多少贴在边缘上，1 是全部贴紧
    usual: np.ndarray          # 平时就偏这么多（量过的）

    @property
    def extra(self) -> np.ndarray:
        """比平时多偏了多少。"""
        return self.shift - self.usual

    def undo(self, T: np.ndarray) -> np.ndarray:
        """想让手实际到达 T（N,4,4），应该让它去哪。"""
        out, turn = np.array(T, dtype=np.float64), _turn(-self.yaw)
        out[:, :3, :3] = turn @ out[:, :3, :3]
        out[:, :3, 3] = (out[:, :3, 3] - self.shift - self.pivot) @ turn.T + self.pivot
        return out

    @property
    def clear(self) -> bool:
        """轮廓对准了没有。"""
        return self.points >= MIN_POINTS and self.miss_px <= MAX_MISS_PX

    @property
    def small(self) -> bool:
        """差得不太离谱，可以补。"""
        if self.usual.any():
            return float(np.linalg.norm(self.extra)) <= ODD_M
        return bool((np.abs(self.shift) <= MAX_SHIFT_M).all())


def toward_cameras(cameras: list[np.ndarray], at: np.ndarray) -> np.ndarray:
    """从 at 往两台相机看过去的方向（取中间，单位向量）。cameras: 相机的位置，和 at 在同一个坐标系里。"""
    d = np.array(cameras) - at
    s = (d / np.linalg.norm(d, axis=1, keepdims=True)).sum(0)
    return s / np.linalg.norm(s)


def _turn(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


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
    def _to_edge(gray: np.ndarray, uv: np.ndarray, n: np.ndarray, reach: int) -> tuple[np.ndarray, np.ndarray]:
        """每个轮廓点沿法向往内外各找 reach 像素，取最像"里暗外亮"的边缘。返回 (离边缘多远, 找到没有)。"""
        t = np.arange(-reach - 2, reach + 2.01, 0.5)
        at = (uv[:, None] + t[None, :, None] * n[:, None]).astype(np.float32)
        val = cv2.remap(gray, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        step, inner, t = val[:, 6:] - val[:, :-6], val[:, :-6], t[3:-3]          # 外侧 1.5 像素减内侧 1.5 像素
        cost = np.where((step > 22) & (inner < 95), step - 0.8 * np.abs(t), -np.inf)
        k = cost.argmax(1)
        inside = (uv > 8).all(1) & (uv < np.array(gray.shape[::-1]) - 9).all(1)
        return t[k], np.isfinite(cost.max(1)) & (np.abs(t[k]) <= reach) & inside

    def _settle(self, work: list, pivot: np.ndarray, x: np.ndarray, reaches: list[int], usual: np.ndarray, sure: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, int, float]:
        """从 x（平移 3 个数 + 转角）开始，一轮轮把轮廓贴到边缘上。usual: 平时是多少，sure: 对它有多肯定（信息矩阵）。返回 (x, 信息矩阵, 对准误差, 对上几个点, 贴合程度)。"""
        for reach in reaches:
            A, b, miss, points, fit, total = sure.copy(), sure @ (usual - x), [0.0], 0, 0.0, 0
            for view, gray, world, n in work:
                arm = (world - pivot) @ _turn(x[3]).T
                now = arm + pivot + x[:3]
                uv = view.project(now)
                d, ok = self._to_edge(gray, uv, n, reach)
                total += len(d)
                if ok.sum() < 12:
                    continue
                now, arm, m, d, uv = now[ok], arm[ok], n[ok], d[ok], uv[ok]
                moves = [np.eye(3)[0], np.eye(3)[1], np.eye(3)[2], np.column_stack([-arm[:, 1], arm[:, 0], np.zeros(len(arm))])]
                J = np.column_stack([((view.project(now + 1e-4 * v) - uv) * m).sum(1) / 1e-4 for v in moves])
                off = d - np.median(d)
                like = 1.0 / (1.0 + (off / 1.2) ** 2)
                weight = min(1.0, WORTH / len(d)) * like
                Jw, mass = J.T @ weight, weight.sum() + 1.0 / FAT_PX**2                 # 消掉"整体胀缩"这个未知数
                A += (J * weight[:, None]).T @ J - np.outer(Jw, Jw) / mass
                b += J.T @ (weight * d) - Jw * (weight @ d) / mass
                miss.append(float(np.median(np.abs(off))))
                points += len(d)
                fit += float((like / (1.0 + (d / 3.0) ** 2)).sum())
            x = x + np.linalg.solve(A, b)
        return x, A, max(miss), points, fit / max(total, 1)

    def look(self, views: dict[str, CameraView], q: np.ndarray, opening_m: float, usual_m: np.ndarray | None = None) -> Seen | None:
        """views 的相机位姿要在 left_base 里。usual_m: 平时就偏多少（量过的话）。看不清时返回 None。"""
        T = self.kin.fk_link6(q)
        pivot = T[:3, 3] + TIP_Z_M * T[:3, 2]
        usual, sure = np.zeros(4), np.diag(1.0 / PRIOR**2)
        if usual_m is not None and np.any(usual_m):
            usual[:3] = usual_m
            sight = toward_cameras([v.T_left_cam[:3, 3] for v in views.values()], pivot)
            sure[:3, :3] += np.outer(sight, sight) / ALONG_M**2
        grays = [cv2.GaussianBlur(cv2.cvtColor(v.rgb_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.0) for v in views.values()]

        def outlines(x: np.ndarray) -> list:
            """手偏了 x 以后，每台相机里的轮廓；3D 点换回没偏时的位置再返回。"""
            moved, turn = T.copy(), _turn(x[3])
            moved[:3, :3] = turn @ T[:3, :3]
            moved[:3, 3] = turn @ (T[:3, 3] - pivot) + pivot + x[:3]
            got = [(v, g, *self._outline(v, moved, opening_m)) for v, g in zip(views.values(), grays)]
            return [(v, g, (w - pivot - x[:3]) @ turn + pivot, n) for v, g, w, n in got if len(w) >= 12]

        work = outlines(usual)
        if not work:
            return None
        # 从几个不同的位置开始贴，免得贴到旁边的边缘上去
        y, along = T[:3, 1], np.cross(T[:3, 1], [0.0, 0.0, 1.0])
        starts = [np.zeros(4), *(np.r_[k * v, 0.0] for v in (y, along) for k in (0.006, -0.006)), np.array([0, 0, 0, 0.03]), np.array([0, 0, 0, -0.03])]
        tries = [self._settle(work, pivot, usual + s, STEPS, usual, sure) for s in starts]
        best = max(tries, key=lambda r: r[4] - 0.02 * float((r[0] - usual) @ sure @ (r[0] - usual)))[0]
        work = outlines(best) or work
        x, A, miss, points, fit = self._settle(work, pivot, best, STEPS[-3:], usual, sure)
        return Seen(x[:3], float(x[3]), pivot, np.sqrt(np.diag(np.linalg.inv(A))), miss, points, fit, usual[:3])

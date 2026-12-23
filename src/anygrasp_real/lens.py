"""D435 彩色镜头的畸变修正。

厂家文件把两台俯视相机的畸变写成 0，但实测和两台腕部相机的镜头一样有明显畸变（画面边上偏好几个像素），
深度读数也长了约 1.5%（用钢尺和标定板核对过）。深度图本来就是按"厂家针孔模型"对齐的，所以只需要：
  彩色图重采样到厂家针孔模型；深度除以 depth_scale。
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any

import cv2
import numpy as np

REF_FOCAL_PX = 605.0        # 光心偏移以 640x480 画面的像素为单位


@dataclasses.dataclass(frozen=True)
class Lens:
    focal_scale: float = 1.0
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    shift_px: tuple[float, float] = (0.0, 0.0)
    depth_scale: float = 1.0

    @classmethod
    def from_json(cls, d: dict[str, Any] | None) -> "Lens":
        if not d:
            return cls()
        return cls(float(d["focal_scale"]), *(float(v) for v in d["k"]), tuple(float(v) for v in d["shift_px"]), float(d["depth_scale"]))

    def to_json(self) -> dict[str, Any]:
        return {"focal_scale": self.focal_scale, "k": [self.k1, self.k2, self.k3], "shift_px": list(self.shift_px), "depth_scale": self.depth_scale}

    @property
    def dist(self) -> np.ndarray:
        return np.array([self.k1, self.k2, 0.0, 0.0, self.k3])

    def true_K(self, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
        dx, dy = (v / REF_FOCAL_PX for v in self.shift_px)
        return np.array([[fx * self.focal_scale, 0, cx + dx * fx], [0, fy * self.focal_scale, cy + dy * fy], [0, 0, 1.0]])

    def normalise(self, uv: np.ndarray, factory: tuple[float, float, float, float]) -> np.ndarray:
        """原始像素 → 去畸变后的归一化坐标 (x/z, y/z)。"""
        pts = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.undistortPointsIter(pts, self.true_K(*factory), self.dist, None, None, (3, 60, 1e-10)).reshape(-1, 2)

    def rectify(self, bgr: np.ndarray, factory: tuple[float, float, float, float], out: tuple[float, float, float, float] | None = None,
                size: tuple[int, int] | None = None, interp: int = cv2.INTER_CUBIC) -> np.ndarray:
        """原始彩色图 → 厂家针孔模型下的无畸变图（out/size 可另指定输出针孔）。"""
        size = (bgr.shape[1], bgr.shape[0]) if size is None else size
        m = _maps(self, factory, factory if out is None else out, size)
        return cv2.remap(bgr, *m, interp, borderMode=cv2.BORDER_REPLICATE)


@functools.lru_cache(maxsize=8)
def _maps(lens: Lens, factory: tuple, out: tuple, size: tuple[int, int]):
    fx, fy, cx, cy = out
    N = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    return cv2.initUndistortRectifyMap(lens.true_K(*factory), lens.dist, None, N, size, cv2.CV_32FC1)

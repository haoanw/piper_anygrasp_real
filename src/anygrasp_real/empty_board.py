"""记住空木板的样子，像电子秤去皮。

木板上的凹槽、花纹、污渍，深度相机会测高十来毫米，轮廓又清楚，看着就像矮矮的东西。
它们和空木板照片上同一处的图案一样，真的东西不会；所以矮的"东西"先和空木板比一比。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .changes import _grow, _pattern

FLAT_M = 0.020              # 比这矮的才比；再高就不会是木板自己
NEAR_PX = 40                # 木板后来挪了不到这么多像素（约 4 厘米）也认得
TURNS_DEG = (-6.0, -3.0, 0.0, 3.0, 6.0)
AROUND_PX = 7               # 连同轮廓外面这么宽的一圈一起比
ALIKE = 0.80                # 图案的相似程度（1 是一模一样）到这么高，就是同一处。真机照片上量过：凹槽 1.00，真的东西最高 0.58


class EmptyBoard:
    def __init__(self, path: Path) -> None:
        self.path, self.bgr, self.hidden, self._ref = path, None, None, None
        try:
            with np.load(path) as f:
                self._use(f["bgr"], f["hidden"])
        except (OSError, KeyError, ValueError):
            pass

    def _use(self, bgr: np.ndarray, hidden: np.ndarray) -> None:
        self.bgr, self.hidden = bgr, hidden
        self._ref = np.where(_grow(hidden, 4), 0.0, _pattern(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))).astype(np.float32)

    def remember(self, bgr: np.ndarray, hidden: np.ndarray) -> None:
        """木板现在是空的，记下来。hidden: 手臂挡着的地方，原来记过的就留着原来的。"""
        bgr, hidden = bgr.copy(), hidden.copy()
        if self.bgr is not None and self.bgr.shape == bgr.shape:
            old = hidden & ~self.hidden
            bgr[old] = self.bgr[old]
            hidden &= self.hidden
        self._use(bgr, hidden)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = self.path.with_name(self.path.stem + ".new.npz")
        np.savez_compressed(new, bgr=bgr, hidden=hidden)
        new.replace(self.path)

    def alike(self, bgr: np.ndarray, mask: np.ndarray) -> float:
        """照片上 mask 这一块（木板坐标不用对得很准），和空木板上差不多同一处有多像。没记过空木板是 0。"""
        if self._ref is None or self._ref.shape != mask.shape or not mask.any():
            return 0.0
        zone = _grow(mask, AROUND_PX)
        ys, xs = np.nonzero(zone)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        now = _pattern(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))[y0:y1, x0:x1].astype(np.float32)
        part = zone[y0:y1, x0:x1].astype(np.float32)
        wide = cv2.copyMakeBorder(self._ref, NEAR_PX, NEAR_PX, NEAR_PX, NEAR_PX, cv2.BORDER_CONSTANT, value=0.0)[y0 : y1 + 2 * NEAR_PX, x0 : x1 + 2 * NEAR_PX]
        best, (h, w) = 0.0, now.shape
        for deg in TURNS_DEG:
            M = cv2.getRotationMatrix2D(((w - 1) / 2.0, (h - 1) / 2.0), deg, 1.0)
            t, m = (cv2.warpAffine(a, M, (w, h), flags=f) for a, f in ((now, cv2.INTER_LINEAR), (part, cv2.INTER_NEAREST)))
            if m.sum() < 60:
                continue
            score = cv2.matchTemplate(wide, t, cv2.TM_CCOEFF_NORMED, mask=m)
            best = max(best, float(np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0).clip(-1.0, 1.0).max()))
        return best

    def is_board(self, bgr: np.ndarray, mask: np.ndarray) -> bool:
        return self.alike(bgr, mask) > ALIKE

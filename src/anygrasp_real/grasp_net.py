"""抓取打分网络：看两指之间和周围的局部外形，预测这一抓成功的概率。

用 tools/collect_grasps.py 的物理仿真数据训练（tools/train_quality.py），权重在 grasp_net.npz。推理只用 numpy，不占显卡。
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("grasp_net.npz")


def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3x3 卷积，四周补零，输出尺寸不变，带 ReLU。x: (N, H, W, C)，w: (9*C, 输出通道)。"""
    n, h, wd, c = x.shape
    p = np.zeros((n, h + 2, wd + 2, c), dtype=np.float32)
    p[:, 1:-1, 1:-1] = x
    cols = np.empty((n, h, wd, 9, c), dtype=np.float32)
    for k in range(9):
        i, j = divmod(k, 3)
        cols[:, :, :, k] = p[:, i : i + h, j : j + wd]
    y = cols.reshape(-1, 9 * c) @ w + b
    return np.maximum(y, 0.0, out=y).reshape(n, h, wd, -1)


def _pool(x: np.ndarray) -> np.ndarray:
    n, h, w, c = x.shape
    x = x[:, : h // 2 * 2, : w // 2 * 2].reshape(n, h // 2, 2, w // 2, 2, c)
    return x.max(axis=(2, 4))


class GraspNet:
    def __init__(self, path: Path = WEIGHTS) -> None:
        z = np.load(path)
        self.nets = [{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}/")} for i in range(int(z["count"]))]

    def _one(self, net: dict[str, np.ndarray], x: np.ndarray, context: np.ndarray, feat: np.ndarray) -> np.ndarray:
        x = _pool(_conv(_conv(x, net["c0w"], net["c0b"]), net["c1w"], net["c1b"]))
        x = _pool(_conv(x, net["c2w"], net["c2b"]))
        x = _pool(_conv(x, net["c3w"], net["c3b"]))
        side = np.concatenate([context, np.clip((feat - net["mid"]) / net["scale"], -3.0, 3.0)], axis=1)
        h = np.concatenate([x.transpose(0, 3, 1, 2).reshape(len(x), -1), side], axis=1).astype(np.float32)
        for k in ("f0", "f1"):
            h = np.maximum(h @ net[k + "w"] + net[k + "b"], 0.0)
        return (h @ net["f2w"] + net["f2b"])[:, 0]

    def __call__(self, patch: np.ndarray, context: np.ndarray, feat: np.ndarray) -> np.ndarray:
        """成功概率 (N,)。patch、context 见 ObjectSolid 的同名方法，feat 是 ObjectSolid.evaluate 的特征。"""
        out = np.zeros(len(patch))
        turned = context.copy()
        turned[:, 2] *= -1.0                  # 夹爪左右对称：镜像一遍取平均
        for i in range(0, len(patch), 8):     # 小批量，中间结果放得进缓存，快得多
            s = slice(i, i + 8)
            x = patch[s].transpose(0, 2, 3, 1).astype(np.float32)
            for net in self.nets:
                out[s] += self._one(net, x, context[s], feat[s]) + self._one(net, x[:, ::-1], turned[s], feat[s])
        return 1.0 / (1.0 + np.exp(-out / (2 * len(self.nets))))


@functools.cache
def grasp_net() -> GraspNet | None:
    """没有训练好的权重时返回 None，改用公式打分。"""
    return GraspNet() if WEIGHTS.exists() else None
